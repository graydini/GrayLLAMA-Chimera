// fork-only: the disk-cache side of llama_context on GrayLLAMA's state-v2 serializer.
// Range saves filter positional cells through memory->state_write_range; classes without a
// range override write the whole sequence. Deferred captures are eager.
// See include/llama-fork.h for the C API.

#include "llama-context-state-ext.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

// Streams bytes into a caller-provided sink.
class llama_io_write_sink : public llama_io_write_i {
public:
    llama_io_write_sink(const llama_state_sink & sink) : sink(sink) {}

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        while (size > 0) {
            size_t avail = 0;
            void * dst = reserve(size, avail);
            memcpy(dst, p, avail);
            sink.commit(sink.user_data, avail);
            p            += avail;
            size         -= avail;
            size_written += avail;
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        while (size > 0) {
            size_t avail = 0;
            void * dst = reserve(size, avail);
            ggml_backend_tensor_get(tensor, dst, offset, avail);
            sink.commit(sink.user_data, avail);
            offset       += avail;
            size         -= avail;
            size_written += avail;
        }
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    void * reserve(size_t n, size_t & avail) {
        avail = 0;
        void * dst = sink.reserve(sink.user_data, n, &avail);
        if (dst == nullptr || avail == 0) {
            throw std::runtime_error("the state sink refused the write");
        }
        avail = std::min(avail, n);
        return dst;
    }

    const llama_state_sink & sink;
    size_t size_written = 0;
};

// Counts the bytes and keeps the first n_head of them, tensor data as zeros.
class llama_io_write_head : public llama_io_write_i {
public:
    llama_io_write_head(uint8_t * head, size_t n_head) : head(head), n_head(n_head) {
        if (head != nullptr && n_head > 0) {
            memset(head, 0, n_head);
        }
    }

    void write(const void * src, size_t size) override {
        if (head != nullptr && size_written < n_head) {
            memcpy(head + size_written, src, std::min(size, n_head - size_written));
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * head;
    size_t    n_head;
    size_t    size_written = 0;
};

// Eager capture for the deferred-capture API: every byte is copied at capture time.
struct llama_state_deferred {
    std::vector<uint8_t> bytes;
    size_t emitted = 0;
    llama_state_deferred_flush_cb flush_cb = nullptr;
    void * flush_ud = nullptr;
};

class llama_io_write_vector : public llama_io_write_i {
public:
    explicit llama_io_write_vector(std::vector<uint8_t> & out) : out(out) {}

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        out.insert(out.end(), p, p + size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = out.size();
        out.resize(at + size);
        ggml_backend_tensor_get(tensor, out.data() + at, offset, size);
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    std::vector<uint8_t> & out;
    size_t size_written = 0;
};

class llama_io_write_file_ext : public llama_io_write_i {
public:
    explicit llama_io_write_file_ext(llama_file * file) : file(file) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp.resize(size);
        ggml_backend_tensor_get(tensor, temp.data(), offset, size);
        write(temp.data(), temp.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp;
};

bool llama_context::kv_v_trans() const {
    return mem_v_trans;
}

uint32_t llama_context::kv_n_stream() const {
    return cparams.kv_unified ? 1 : cparams.n_seq_max;
}

size_t llama_context::state_seq_save_sink(llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count, const llama_state_sink & sink) {
    llama_io_write_sink io(sink);

    const uint32_t hdr[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, (uint32_t) n_token_count };
    io.write(hdr, sizeof(hdr));
    io.write(tokens, sizeof(llama_token) * n_token_count);

    if (memory) {
        memory->state_write_range(io, seq_id, p0, p1, 0);
    }

    return io.n_bytes();
}

void llama_context::state_seq_write_for_capture(llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count) {
    const uint32_t hdr[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, (uint32_t) n_token_count };
    io.write(hdr, sizeof(hdr));
    io.write(tokens, sizeof(llama_token) * n_token_count);

    if (memory) {
        memory->state_write_range(io, seq_id, p0, p1, 0);
    }
}

size_t llama_context::state_seq_save_file_range(llama_seq_id seq_id, const char * filepath, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count) {
    if (llama_memory_status_is_fail(memory_update(false))) {
        return 0;
    }
    llama_file file(filepath, "wb");

    const uint32_t hdr[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, (uint32_t) n_token_count };
    file.write_raw(hdr, sizeof(hdr));
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    llama_io_write_file_ext io(&file);
    if (memory) {
        memory->state_write_range(io, seq_id, p0, p1, 0);
    }

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(hdr) + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_seq_get_size_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint8_t * head, size_t n_head) {
    llama_io_write_head io(head, n_head);
    if (memory) {
        memory->state_write_range(io, seq_id, p0, p1, 0);
    }
    return io.n_bytes();
}

size_t llama_context::state_seq_get_size_deferred(llama_seq_id seq_id, llama_pos p0, llama_pos p1, size_t n_token_count, size_t * n_deferred) {
    std::vector<llama_token> toks(n_token_count, 0);
    llama_io_write_head io(nullptr, 0);
    state_seq_write_for_capture(io, seq_id, p0, p1, toks.data(), toks.size());
    if (n_deferred) {
        *n_deferred = 0;
    }
    return io.n_bytes();
}

llama_state_deferred * llama_context::state_seq_save_deferred(llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count) {
    std::unique_ptr<llama_state_deferred> d(new llama_state_deferred());
    llama_io_write_vector io(d->bytes);
    state_seq_write_for_capture(io, seq_id, p0, p1, tokens, n_token_count);
    return d.release();
}

bool llama_state_seq_flags_supported(const llama_memory_i * memory, llama_state_seq_flags flags, const char * func) {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_SKIP_POSITIONAL) && (flags & LLAMA_STATE_SEQ_FLAGS_SKIP_SIDE)) {
        LLAMA_LOG_ERROR("%s: SKIP_POSITIONAL and SKIP_SIDE together would load nothing\n", func);
        return false;
    }
    if ((flags & LLAMA_STATE_SEQ_FLAGS_SKIP_SIDE) && (!memory || !memory->state_can_skip_side())) {
        LLAMA_LOG_ERROR("%s: this memory type cannot load the positional state alone\n", func);
        return false;
    }
    if ((flags & LLAMA_STATE_SEQ_FLAGS_SKIP_POSITIONAL) && (!memory || !memory->state_can_skip_positional())) {
        LLAMA_LOG_ERROR("%s: this memory type cannot load the side-state alone\n", func);
        return false;
    }
    return true;
}

//
// C API (include/llama-fork.h)
//

bool llama_kv_v_trans(const llama_context * ctx) {
    return ctx->kv_v_trans();
}

uint32_t llama_kv_n_stream(const llama_context * ctx) {
    return ctx->kv_n_stream();
}

bool llama_memory_can_skip_positional(llama_memory_t mem) {
    return mem != nullptr && mem->state_can_skip_positional();
}

bool llama_memory_can_skip_side(llama_memory_t mem) {
    return mem != nullptr && mem->state_can_skip_side();
}

size_t llama_state_seq_save_file_range(llama_context * ctx, const char * filepath, llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file_range(seq_id, filepath, p0, p1, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_save_sink(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count, const llama_state_sink * sink) {
    if (sink == nullptr || sink->reserve == nullptr || sink->commit == nullptr) {
        return 0;
    }

    ctx->synchronize();

    try {
        return ctx->state_seq_save_sink(seq_id, p0, p1, tokens, n_token_count, *sink);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_get_size_range(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint8_t * head, size_t n_head) {
    ctx->synchronize();

    try {
        return ctx->state_seq_get_size_range(seq_id, p0, p1, head, n_head);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting sequence state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_get_size_deferred(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, size_t n_token_count, size_t * n_deferred) {
    try {
        return ctx->state_seq_get_size_deferred(seq_id, p0, p1, n_token_count, n_deferred);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error sizing a deferred sequence state capture: %s\n", __func__, err.what());
        return 0;
    }
}

llama_state_deferred * llama_state_seq_save_deferred(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_deferred(seq_id, p0, p1, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error capturing sequence state: %s\n", __func__, err.what());
        return nullptr;
    }
}

size_t llama_state_deferred_size(const llama_state_deferred * d) {
    return d ? d->bytes.size() : 0;
}

size_t llama_state_deferred_n_deferred(const llama_state_deferred * /* d */) {
    return 0;
}

size_t llama_state_deferred_n_pending(const llama_state_deferred * /* d */) {
    return 0;
}

uint32_t llama_state_deferred_n_forced(const llama_state_deferred * /* d */) {
    return 0;
}

void llama_state_deferred_set_flush_cb(llama_state_deferred * d, llama_state_deferred_flush_cb cb, void * user_data) {
    if (d) {
        d->flush_cb = cb;
        d->flush_ud = user_data;
    }
}

size_t llama_state_deferred_emit(llama_state_deferred * d, const llama_state_sink * sink, size_t max_bytes, bool * done) {
    if (done) {
        *done = true;
    }
    if (!d || !sink || !sink->reserve || !sink->commit) {
        return 0;
    }
    const size_t total = d->bytes.size();
    size_t n = 0;
    while (d->emitted < total && (max_bytes == 0 || n < max_bytes)) {
        const size_t want = max_bytes == 0 ? total - d->emitted : std::min(total - d->emitted, max_bytes - n);
        size_t avail = 0;
        void * dst = sink->reserve(sink->user_data, want, &avail);
        if (dst == nullptr || avail == 0) {
            if (done) {
                *done = d->emitted == total;
            }
            return n; // no room now; continue later
        }
        avail = std::min(avail, want);
        memcpy(dst, d->bytes.data() + d->emitted, avail);
        sink->commit(sink->user_data, avail);
        d->emitted += avail;
        n          += avail;
    }
    if (done) {
        *done = d->emitted == total;
    }
    return n;
}

void llama_state_deferred_free(llama_state_deferred * d) {
    delete d;
}

void llama_state_deferred_set_hook_enabled(bool /* enabled */) {
}

size_t llama_state_seq_load_file_ext(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_state_seq_flags flags, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}
