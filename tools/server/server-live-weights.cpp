#include "server-live-weights.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include "../../src/llama-model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct disk_loc {
    std::string path;
    uint64_t offset = 0;
    uint64_t size    = 0;
};

struct map_range {
    uintptr_t start = 0;
    uintptr_t end   = 0;
    std::string path;
};

struct tensor_sel {
    size_t row_start  = 0;
    size_t n_rows     = 0;
    size_t elem_start = 0;
    size_t elem_count = 0;
    size_t byte_start = 0;
    size_t byte_count = 0;
};

struct undo_part {
    std::string name;
    size_t byte_offset = 0;
    std::vector<uint8_t> old_bytes;
};

struct undo_op {
    std::string description;
    std::vector<undo_part> parts;
    size_t bytes = 0;
};

using vk_mapped_ptr_fn = void * (*)(const ggml_tensor *, size_t *);

vk_mapped_ptr_fn get_vk_mapped_ptr_fn() {
    static vk_mapped_ptr_fn fn = []() -> vk_mapped_ptr_fn {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
        if (!reg) {
            return nullptr;
        }
        return (vk_mapped_ptr_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tensor_mapped_ptr");
    }();
    return fn;
}

std::string json_string(const json & body, const std::string & key, const std::string & def = "") {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_string()) {
        throw std::runtime_error("field \"" + key + "\" must be a string");
    }
    return body.at(key).get<std::string>();
}

int64_t json_int(const json & body, const std::string & key, int64_t def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_number_integer() && !body.at(key).is_number()) {
        throw std::runtime_error("field \"" + key + "\" must be an integer");
    }
    return body.at(key).get<int64_t>();
}

double json_num(const json & body, const std::string & key, double def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_number()) {
        throw std::runtime_error("field \"" + key + "\" must be a number");
    }
    return body.at(key).get<double>();
}

bool json_bool(const json & body, const std::string & key, bool def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_boolean()) {
        throw std::runtime_error("field \"" + key + "\" must be a boolean");
    }
    return body.at(key).get<bool>();
}

std::string hex_ptr(const void * p) {
    if (!p) {
        return std::string();
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)(uintptr_t) p);
    return buf;
}

bool is_editable_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

} // namespace

struct server_live_weights::impl {
    std::mutex mutex;

    llama_model * cached_model = nullptr;
    std::string cached_path;

    // tensor map from the live model
    std::unordered_map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> tensor_order;

    // GGUF source locations (read-only, for restore and original values)
    bool disk_ready = false;
    std::unordered_map<std::string, disk_loc> disk;

    // live edit tracking
    std::set<std::string> edited;
    std::vector<undo_op> history;
    size_t history_bytes = 0;

    static constexpr size_t MAX_UNDO_BYTES = 512ull * 1024ull * 1024ull;

    void reset_state() {
        cached_model = nullptr;
        cached_path.clear();
        tensors.clear();
        tensor_order.clear();
        disk.clear();
        disk_ready = false;
        edited.clear();
        history.clear();
        history_bytes = 0;
    }

    void ensure_model(llama_model * model, const std::string & model_path) {
        if (!model) {
            throw std::runtime_error("no model is loaded");
        }
        if (cached_model == model && cached_path == model_path && !tensor_order.empty()) {
            return;
        }
        reset_state();
        cached_model = model;
        cached_path   = model_path;

        const auto & map = llama_internal_get_tensor_map(model);
        tensor_order.reserve(map.size());
        for (const auto & kv : map) {
            if (!kv.second) {
                continue;
            }
            tensors[kv.first] = kv.second;
            tensor_order.push_back(kv.first);
        }
        if (tensor_order.empty()) {
            throw std::runtime_error("the loaded model has no tensors");
        }
    }

    void ensure_disk() {
        if (disk_ready) {
            return;
        }
        disk.clear();

        std::vector<std::string> shard_paths;
        const std::filesystem::path p(cached_path);
        const std::string fname = p.filename().string();
        static const std::regex split_re(R"(^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$)");
        std::smatch m;
        if (std::regex_match(fname, m, split_re)) {
            const std::string base  = m[1].str();
            const int total         = std::stoi(m[3].str());
            const auto dir          = p.parent_path();
            for (int i = 1; i <= total; i++) {
                char num[32];
                snprintf(num, sizeof(num), "%05d", i);
                std::filesystem::path sp = dir / (base + "-" + num + "-of-" + m[3].str() + ".gguf");
                if (!std::filesystem::exists(sp)) {
                    throw std::runtime_error("model shard not found: " + sp.string());
                }
                shard_paths.push_back(sp.string());
            }
        } else {
            shard_paths.push_back(cached_path);
        }

        for (const auto & sp : shard_paths) {
            gguf_init_params gp;
            gp.no_alloc = true;
            gp.ctx      = nullptr;
            gguf_context * gctx = gguf_init_from_file(sp.c_str(), gp);
            if (!gctx) {
                throw std::runtime_error("failed to read GGUF metadata: " + sp);
            }
            const int64_t n = gguf_get_n_tensors(gctx);
            const uint64_t data_off = (uint64_t) gguf_get_data_offset(gctx);
            for (int64_t i = 0; i < n; i++) {
                disk_loc loc;
                loc.path   = sp;
                loc.offset = data_off + (uint64_t) gguf_get_tensor_offset(gctx, i);
                loc.size   = (uint64_t) gguf_get_tensor_size(gctx, i);
                disk[gguf_get_tensor_name(gctx, i)] = std::move(loc);
            }
            gguf_free(gctx);
        }
        disk_ready = true;
    }

    ggml_tensor * find_tensor(const std::string & name) {
        auto it = tensors.find(name);
        if (it == tensors.end() || !it->second) {
            throw std::runtime_error("unknown tensor: " + name);
        }
        return it->second;
    }

    const disk_loc & find_disk(const std::string & name, size_t expected_size) {
        ensure_disk();
        auto it = disk.find(name);
        if (it == disk.end()) {
            throw std::runtime_error("tensor not found in GGUF file: " + name);
        }
        if (it->second.size < expected_size) {
            throw std::runtime_error("GGUF tensor size is smaller than live tensor size: " + name);
        }
        return it->second;
    }

    static std::string buffer_name(ggml_tensor * t) {
        if (!t || !t->buffer) {
            return {};
        }
        const char * n = ggml_backend_buffer_name(t->buffer);
        return n ? std::string(n) : std::string();
    }

    static bool is_gpu_tensor(ggml_tensor * t) {
        if (!t || !t->buffer) {
            return false;
        }
        const std::string bn = buffer_name(t);
        if (bn.find("Vulkan") == std::string::npos && bn.find("GPU") == std::string::npos && bn.find("CUDA") == std::string::npos) {
            return false;
        }
        return !ggml_backend_buffer_is_host(t->buffer);
    }

    // Returns the host-accessible mapping pointer of the live GPU tensor and
    // its byte offset within that Vulkan buffer. Null when not mapped.
    static uint8_t * live_tensor_base(ggml_tensor * t, size_t * offset) {
        if (!t || !t->buffer) {
            return nullptr;
        }
        ggml_backend_buffer_t buf = t->buffer;
        const char * bn = ggml_backend_buffer_name(buf);
        if (!bn || std::string(bn).find("Vulkan") == std::string::npos) {
            if (ggml_backend_buffer_is_host(buf)) {
                return nullptr;
            }
        }
        vk_mapped_ptr_fn fn = get_vk_mapped_ptr_fn();
        if (!fn) {
            return nullptr;
        }
        size_t off = 0;
        void * base = fn(t, &off);
        if (!base) {
            return nullptr;
        }
        if (offset) {
            *offset = off;
        }
        return (uint8_t *) base;
    }

    static std::vector<map_range> read_maps() {
        std::vector<map_range> out;
        std::ifstream f("/proc/self/maps");
        if (!f) {
            return out;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.find("/dev/dri/") == std::string::npos) {
                continue;
            }
            unsigned long long a = 0, b = 0;
            if (sscanf(line.c_str(), "%llx-%llx", &a, &b) != 2) {
                continue;
            }
            map_range r;
            r.start = (uintptr_t) a;
            r.end   = (uintptr_t) b;
            const auto pos = line.find('/');
            if (pos != std::string::npos) {
                r.path = line.substr(pos);
            }
            out.push_back(std::move(r));
        }
        return out;
    }

    static bool in_mapping(const std::vector<map_range> & maps, const void * ptr, size_t bytes) {
        if (!ptr || bytes == 0) {
            return false;
        }
        const uintptr_t a = (uintptr_t) ptr;
        const uintptr_t b = a + bytes;
        for (const auto & m : maps) {
            if (a >= m.start && b <= m.end) {
                return true;
            }
        }
        return false;
    }

    static std::vector<uint8_t> read_file_range(const std::string & path, uint64_t offset, size_t size) {
        if (size == 0) {
            return {};
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("failed to open model file: " + path);
        }
        f.seekg((std::streamoff) offset, std::ios::beg);
        if (!f) {
            throw std::runtime_error("failed to seek model file: " + path);
        }
        std::vector<uint8_t> out(size);
        f.read((char *) out.data(), (std::streamsize) size);
        if ((size_t) f.gcount() != size) {
            throw std::runtime_error("short read from model file: " + path);
        }
        return out;
    }

    static tensor_sel resolve_selection(ggml_tensor * t, const json & req, bool read_slice, int64_t & col, int64_t & n) {
        if (!t) {
            throw std::runtime_error("tensor is null");
        }
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        const int64_t ne2 = t->ne[2] * t->ne[3];
        if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
            throw std::runtime_error("tensor has invalid dimensions");
        }
        const size_t blck = ggml_blck_size(t->type);
        if (blck == 0) {
            throw std::runtime_error("unsupported tensor type");
        }
        if (ggml_is_quantized(t->type) && ((size_t) ne0 % blck) != 0) {
            throw std::runtime_error("tensor row is not aligned to its quant block size");
        }

        const std::string scope = json_string(req, "scope", "tensor");
        tensor_sel s;
        if (scope == "tensor") {
            s.row_start = 0;
            s.n_rows    = (size_t) (ne1 * ne2);
        } else if (scope == "row") {
            const int64_t row   = json_int(req, "row", 0);
            const int64_t block = json_int(req, "block", 0);
            if (row < 0 || row >= ne1) {
                throw std::runtime_error("row out of range for tensor");
            }
            if (block < 0 || block >= ne2) {
                throw std::runtime_error("block out of range for tensor");
            }
            s.row_start = (size_t) (row + block * ne1);
            s.n_rows    = 1;
        } else if (scope == "block") {
            const int64_t block = json_int(req, "block", 0);
            if (block < 0 || block >= ne2) {
                throw std::runtime_error("block out of range for tensor");
            }
            s.row_start = (size_t) (block * ne1);
            s.n_rows    = (size_t) ne1;
        } else {
            throw std::runtime_error("unknown scope: " + scope);
        }

        const size_t row_bytes = ggml_row_size(t->type, ne0);
        s.elem_start = s.row_start * (size_t) ne0;
        s.elem_count = s.n_rows * (size_t) ne0;
        s.byte_start = s.row_start * row_bytes;
        s.byte_count = s.n_rows * row_bytes;

        col = 0;
        n   = (int64_t) s.elem_count;
        if (read_slice) {
            col = json_int(req, "col", 0);
            n   = json_int(req, "n", 32);
            if (col < 0) {
                throw std::runtime_error("col must be >= 0");
            }
            if (n < 1) {
                throw std::runtime_error("n must be >= 1");
            }
            if ((size_t) col >= s.elem_count) {
                throw std::runtime_error("col out of range for selection");
            }
            if ((size_t) n > s.elem_count - (size_t) col) {
                n = (int64_t) (s.elem_count - (size_t) col);
            }
            if (n > 4096) {
                n = 4096;
            }
        }
        return s;
    }

    // Dequantize [elem_start, elem_start+count) from the given source pointer
    // (live mapping or a full tensor byte buffer). Used for read-action slices.
    static std::vector<float> dequant_slice(enum ggml_type type, const uint8_t * src, size_t src_bytes,
                                            size_t elem_start, size_t count) {
        if (count == 0) {
            return {};
        }
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        if (!traits) {
            throw std::runtime_error("no type traits for tensor type");
        }
        const size_t blck = traits->blck_size;
        const size_t tsz  = traits->type_size;
        if (blck == 0 || tsz == 0) {
            throw std::runtime_error("unsupported tensor type");
        }
        const size_t first_block = elem_start / blck;
        const size_t last_block  = (elem_start + count - 1) / blck;
        const size_t n_blocks    = last_block - first_block + 1;
        const size_t byte_off    = first_block * tsz;
        const size_t byte_len    = n_blocks * tsz;
        if (byte_off + byte_len > src_bytes) {
            throw std::runtime_error("read past end of tensor");
        }
        if (type == GGML_TYPE_F32) {
            std::vector<float> out(count);
            memcpy(out.data(), src + byte_off + (elem_start - first_block * blck) * sizeof(float), count * sizeof(float));
            return out;
        }
        if (!traits->to_float) {
            throw std::runtime_error(std::string("reading values is not supported for type ") + traits->type_name);
        }
        std::vector<float> out;
        out.reserve(count);
        std::vector<float> block(blck);
        for (size_t b = 0; b < n_blocks; b++) {
            traits->to_float(src + byte_off + b * tsz, block.data(), (int64_t) blck);
            const size_t block_start = (first_block + b) * blck;
            const size_t lo = std::max(elem_start, block_start);
            const size_t hi = std::min(elem_start + count, block_start + blck);
            for (size_t i = lo; i < hi; i++) {
                out.push_back(block[i - block_start]);
            }
        }
        return out;
    }

    static void to_float_chunk(enum ggml_type type, const uint8_t * src, float * dst, size_t elems) {
        if (elems == 0) {
            return;
        }
        if (type == GGML_TYPE_F32) {
            memcpy(dst, src, elems * sizeof(float));
            return;
        }
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("unsupported tensor type for dequantize");
        }
        traits->to_float(src, dst, (int64_t) elems);
    }

    json action_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        const auto maps = read_maps();

        size_t n_editable = 0, n_mapped = 0, n_dev_dri = 0;
        size_t total_bytes = 0, mapped_bytes = 0, dev_dri_bytes = 0;
        std::set<std::string> backends;
        for (const auto & name : tensor_order) {
            ggml_tensor * t = find_tensor(name);
            const size_t nb = ggml_nbytes(t);
            total_bytes += nb;
            backends.insert(buffer_name(t));
            if (is_editable_type(t->type)) {
                n_editable++;
            }
            size_t off = 0;
            uint8_t * base = live_tensor_base(t, &off);
            if (base) {
                n_mapped++;
                mapped_bytes += nb;
                if (in_mapping(maps, base + off, nb)) {
                    n_dev_dri++;
                    dev_dri_bytes += nb;
                }
            }
        }

        json edited_arr = json::array();
        for (const auto & name : edited) {
            edited_arr.push_back(name);
        }
        json hist_arr = json::array();
        for (const auto & op : history) {
            hist_arr.push_back(json {
                {"description", op.description},
                {"bytes", op.bytes},
            });
        }
        json backend_arr = json::array();
        for (const auto & b : backends) {
            backend_arr.push_back(b);
        }
        return json {
            {"model_path", model_path},
            {"model", std::filesystem::path(model_path).filename().string()},
            {"tensor_count", tensor_order.size()},
            {"editable_tensor_count", n_editable},
            {"total_tensor_bytes", total_bytes},
            {"mapped_tensor_count", n_mapped},
            {"mapped_tensor_bytes", mapped_bytes},
            {"dev_dri_tensor_count", n_dev_dri},
            {"dev_dri_tensor_bytes", dev_dri_bytes},
            {"backends", backend_arr},
            {"edited", edited_arr},
            {"can_undo", !history.empty()},
            {"undo_history", hist_arr},
            {"undo_bytes", history_bytes},
            {"undo_limit_bytes", MAX_UNDO_BYTES},
        };
    }

    json action_tensors(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        const auto maps = read_maps();
        json arr = json::array();
        for (const auto & name : tensor_order) {
            ggml_tensor * t = find_tensor(name);
            const size_t nb = ggml_nbytes(t);
            size_t off = 0;
            uint8_t * base = live_tensor_base(t, &off);
            const bool mapped = base != nullptr;
            const bool dev_dri = mapped && in_mapping(maps, base + off, nb);
            const bool gpu = is_gpu_tensor(t);
            json dims = json::array();
            const int nd = ggml_n_dims(t);
            for (int i = 0; i < nd; i++) {
                dims.push_back((int64_t) t->ne[i]);
            }
            arr.push_back(json {
                {"name", name},
                {"type", ggml_type_name(t->type)},
                {"type_id", (int) t->type},
                {"dims", dims},
                {"n_elements", (int64_t) ggml_nelements(t)},
                {"bytes", nb},
                {"row_bytes", ggml_row_size(t->type, t->ne[0])},
                {"backend", buffer_name(t)},
                {"gpu", gpu},
                {"mapped", mapped},
                {"dev_dri_mapped", dev_dri},
                {"editable", gpu && mapped && is_editable_type(t->type)},
                {"readable", true},
                {"edited", edited.count(name) > 0},
                {"address", mapped ? hex_ptr(base + off) : std::string()},
            });
        }
        return json {
            {"tensor_count", tensor_order.size()},
            {"tensors", arr},
        };
    }

    json action_read(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "tensor");
        ggml_tensor * t = find_tensor(name);
        const size_t nb = ggml_nbytes(t);
        const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
        (void) row_bytes;

        int64_t col = 0, n = 0;
        tensor_sel sel = resolve_selection(t, req, true, col, n);
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error("tensor is not on the GPU: " + name);
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error("tensor live memory is not host-mapped: " + name);
        }
        if (off + nb > (size_t) -1) {
            throw std::runtime_error("invalid tensor mapping");
        }
        const size_t count = (size_t) n;
        std::vector<float> vals = dequant_slice(t->type, base + off + sel.byte_start, sel.byte_count,
                                                (size_t) col, count);

        json values = json::array();
        double mean = 0.0, norm2 = 0.0;
        float mn = 0.0f, mx = 0.0f;
        for (size_t i = 0; i < vals.size(); i++) {
            const float v = vals[i];
            values.push_back((double) v);
            if (i == 0) { mn = mx = v; } else { mn = std::min(mn, v); mx = std::max(mx, v); }
            mean += v;
            norm2 += (double) v * (double) v;
        }
        if (!vals.empty()) {
            mean /= (double) vals.size();
        }
        const bool editable = is_gpu_tensor(t) && is_editable_type(t->type) && get_vk_mapped_ptr_fn() != nullptr;
        return json {
            {"tensor", name},
            {"type", ggml_type_name(t->type)},
            {"scope", json_string(req, "scope", "tensor")},
            {"col", col},
            {"n", (int64_t) vals.size()},
            {"values", values},
            {"stats", json {
                {"count", vals.size()},
                {"min", mn},
                {"max", mx},
                {"mean", mean},
                {"norm", std::sqrt(norm2)},
            }},
            {"edited", edited.count(name) > 0},
            {"editable", editable},
            {"address", hex_ptr(base + off + sel.byte_start)},
        };
    }

    void write_bytes_live(ggml_tensor * t, size_t byte_offset, const uint8_t * data, size_t size) {
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error(std::string("refusing to write a non-GPU tensor: ") + ggml_get_name(t));
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error(std::string("tensor live memory is not host-mapped: ") + ggml_get_name(t));
        }
        const size_t nb = ggml_nbytes(t);
        if (byte_offset + size > nb) {
            throw std::runtime_error("write past end of tensor");
        }
        const auto maps = read_maps();
        if (!in_mapping(maps, base + off + byte_offset, size)) {
            throw std::runtime_error(std::string("tensor memory is not in a GPU device mapping (/dev/dri): ") + ggml_get_name(t));
        }
        memcpy(base + off + byte_offset, data, size);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void read_bytes_live(ggml_tensor * t, size_t byte_offset, uint8_t * dst, size_t size) {
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error(std::string("tensor is not on the GPU: ") + ggml_get_name(t));
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error(std::string("tensor live memory is not host-mapped: ") + ggml_get_name(t));
        }
        if (byte_offset + size > ggml_nbytes(t)) {
            throw std::runtime_error("read past end of tensor");
        }
        memcpy(dst, base + off + byte_offset, size);
    }

    json action_op(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "tensor");
        ggml_tensor * t = find_tensor(name);
        if (!is_editable_type(t->type)) {
            throw std::runtime_error(std::string("tensor type is not editable: ") + ggml_type_name(t->type));
        }
        const std::string op = json_string(req, "op");
        const bool track = json_bool(req, "track", true);
        const bool from_disk = json_bool(req, "from_disk", false);

        int64_t dummy_col = 0, dummy_n = 0;
        tensor_sel sel = resolve_selection(t, req, false, dummy_col, dummy_n);
        const size_t nb = ggml_nbytes(t);
        const int64_t ne0 = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, (int64_t) ne0);
        if (sel.byte_start + sel.byte_count > nb) {
            throw std::runtime_error("selection is out of tensor bounds");
        }

        const disk_loc * loc = nullptr;
        if (from_disk) {
            loc = &find_disk(name, nb);
        }

        double value = json_num(req, "value", op == "scale" ? 1.0 : 0.0);
        uint64_t seed = 0;
        bool seeded = false;
        if (op == "noise") {
            if (req.contains("seed") && !req.at("seed").is_null()) {
                seed = (uint64_t) json_int(req, "seed", 0);
                seeded = true;
            } else {
                seed = (uint64_t) std::random_device{}();
            }
            if (value == 0.0) {
                value = 0.01;
            }
        }
        if (op == "zero") {
            value = 0.0;
        }
        if (op != "scale" && op != "add" && op != "set" && op != "zero" && op != "noise") {
            throw std::runtime_error("unknown op: " + op);
        }

        // Read old bytes (for undo) before writing anything.
        std::vector<uint8_t> old_bytes;
        if (track) {
            if (sel.byte_count == 0 || sel.byte_count > MAX_UNDO_BYTES || history_bytes + sel.byte_count > MAX_UNDO_BYTES) {
                throw std::runtime_error("edit is too large for the undo history; use a row or block scope, or restore/undo first");
            }
            old_bytes.resize(sel.byte_count);
            read_bytes_live(t, sel.byte_start, old_bytes.data(), sel.byte_count);
        }

        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error(std::string("tensor live memory is not host-mapped: ") + name);
        }
        // Make sure the target is a GPU device mapping.
        const auto maps = read_maps();
        if (!in_mapping(maps, base + off + sel.byte_start, sel.byte_count)) {
            throw std::runtime_error(std::string("tensor memory is not in a GPU device mapping (/dev/dri): ") + name);
        }

        const size_t blck = ggml_blck_size(t->type);
        const size_t tsz  = ggml_type_size(t->type);
        const size_t n_elems = sel.elem_count;
        const size_t max_chunk_bytes = 32ull * 1024ull * 1024ull;
        size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, row_bytes));
        if (chunk_rows > sel.n_rows) {
            chunk_rows = sel.n_rows;
        }

        std::mt19937_64 rng(seed);
        std::normal_distribution<double> dist(0.0, 1.0);

        size_t rows_done = 0;
        while (rows_done < sel.n_rows) {
            const size_t rows_this = std::min(chunk_rows, sel.n_rows - rows_done);
            const size_t elems_this = rows_this * (size_t) ne0;
            const size_t bytes_this = rows_this * row_bytes;
            const size_t byte_off = sel.byte_start + rows_done * row_bytes;

            std::vector<uint8_t> src_bytes;
            const uint8_t * src_ptr = nullptr;
            if (from_disk) {
                src_bytes = read_file_range(loc->path, loc->offset + byte_off, bytes_this);
                src_ptr = src_bytes.data();
            } else {
                src_ptr = base + off + byte_off;
            }

            std::vector<float> f32(elems_this);
            to_float_chunk(t->type, src_ptr, f32.data(), elems_this);
            for (size_t i = 0; i < elems_this; i++) {
                const double x = (double) f32[i];
                double y = x;
                switch (op[0]) {
                    case 's': // scale or set
                        if (op == "scale") y = x * value;
                        else y = value;
                        break;
                    case 'a': // add
                        y = x + value;
                        break;
                    case 'z': // zero
                        y = 0.0;
                        break;
                    case 'n': // noise
                        y = x + value * dist(rng);
                        break;
                    default:
                        throw std::runtime_error("unknown op: " + op);
                }
                f32[i] = (float) y;
            }

            std::vector<uint8_t> quantized(bytes_this);
            const size_t qbytes = ggml_quantize_chunk(t->type, f32.data(), quantized.data(), 0,
                                                      (int64_t) rows_this, ne0, nullptr);
            if (qbytes != bytes_this) {
                throw std::runtime_error("quantize size mismatch");
            }
            memcpy(base + off + byte_off, quantized.data(), bytes_this);
            rows_done += rows_this;
        }
        (void) blck;
        (void) tsz;
        (void) n_elems;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        if (track) {
            undo_op u;
            u.description = op + " " + name + " (" + json_string(req, "scope", "tensor") + ")";
            u.bytes = sel.byte_count;
            undo_part part;
            part.name = name;
            part.byte_offset = sel.byte_start;
            part.old_bytes = std::move(old_bytes);
            u.parts.push_back(std::move(part));
            history.push_back(std::move(u));
            history_bytes += sel.byte_count;
            edited.insert(name);
        }

        json out {
            {"changed", true},
            {"tensor", name},
            {"op", op},
            {"scope", json_string(req, "scope", "tensor")},
            {"bytes_written", sel.byte_count},
            {"tracked", track},
            {"edited", edited.count(name) > 0},
            {"can_undo", !history.empty()},
        };
        if (op == "noise") {
            out["seed"] = (int64_t) seed;
            out["seeded"] = seeded;
        }
        return out;
    }

    void copy_disk_range_to_live(ggml_tensor * t, const std::string & name, size_t byte_start, size_t byte_count) {
        if (byte_count == 0) {
            return;
        }
        const size_t nb = ggml_nbytes(t);
        const disk_loc & loc = find_disk(name, nb);
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error("tensor is not on the GPU: " + name);
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error("tensor live memory is not host-mapped: " + name);
        }
        const auto maps = read_maps();
        if (!in_mapping(maps, base + off + byte_start, byte_count)) {
            throw std::runtime_error("tensor memory is not in a GPU device mapping (/dev/dri): " + name);
        }
        const size_t chunk = 16ull * 1024ull * 1024ull;
        size_t done = 0;
        while (done < byte_count) {
            const size_t n = std::min(chunk, byte_count - done);
            std::vector<uint8_t> data = read_file_range(loc.path, loc.offset + byte_start + done, n);
            memcpy(base + off + byte_start + done, data.data(), n);
            done += n;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void erase_history_for_tensor(const std::string & name) {
        std::vector<undo_op> kept;
        size_t kept_bytes = 0;
        for (auto & op : history) {
            bool touches = false;
            for (const auto & part : op.parts) {
                if (part.name == name) {
                    touches = true;
                    break;
                }
            }
            if (!touches) {
                kept_bytes += op.bytes;
                kept.push_back(std::move(op));
            }
        }
        history = std::move(kept);
        history_bytes = kept_bytes;
    }

    json action_restore(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const bool all = json_bool(req, "all", false);
        const std::string name = json_string(req, "tensor");
        if (all || name.empty()) {
            std::vector<std::string> names(edited.begin(), edited.end());
            for (const auto & n : names) {
                ggml_tensor * t = find_tensor(n);
                copy_disk_range_to_live(t, n, 0, ggml_nbytes(t));
                erase_history_for_tensor(n);
            }
            for (const auto & n : names) {
                edited.erase(n);
            }
            return json {
                {"changed", !names.empty()},
                {"restored", names},
                {"scope", "all"},
                {"edited", edited.size()},
                {"can_undo", !history.empty()},
            };
        }
        ggml_tensor * t = find_tensor(name);
        const size_t nb = ggml_nbytes(t);
        const std::string scope = json_string(req, "scope", "tensor");
        if (scope == "row" || scope == "block") {
            int64_t dummy_col = 0, dummy_n = 0;
            tensor_sel sel = resolve_selection(t, req, false, dummy_col, dummy_n);
            copy_disk_range_to_live(t, name, sel.byte_start, sel.byte_count);
            return json {
                {"changed", true},
                {"tensor", name},
                {"scope", scope},
                {"bytes_restored", sel.byte_count},
                {"edited", edited.count(name) > 0},
                {"can_undo", !history.empty()},
            };
        }
        copy_disk_range_to_live(t, name, 0, nb);
        erase_history_for_tensor(name);
        edited.erase(name);
        return json {
            {"changed", true},
            {"tensor", name},
            {"scope", "tensor"},
            {"bytes_restored", nb},
            {"edited", edited.count(name) > 0},
            {"can_undo", !history.empty()},
        };
    }

    json action_undo(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        if (history.empty()) {
            throw std::runtime_error("nothing to undo");
        }
        undo_op op = std::move(history.back());
        history.pop_back();
        history_bytes -= op.bytes;
        for (const auto & part : op.parts) {
            ggml_tensor * t = find_tensor(part.name);
            write_bytes_live(t, part.byte_offset, part.old_bytes.data(), part.old_bytes.size());
        }
        for (const auto & part : op.parts) {
            bool still = false;
            for (const auto & h : history) {
                for (const auto & p : h.parts) {
                    if (p.name == part.name) {
                        still = true;
                        break;
                    }
                }
                if (still) break;
            }
            if (!still) {
                edited.erase(part.name);
            }
        }
        return json {
            {"changed", true},
            {"description", op.description},
            {"bytes_restored", op.bytes},
            {"can_undo", !history.empty()},
            {"undo_bytes", history_bytes},
            {"edited_count", edited.size()},
        };
    }

    json handle(const json & request, llama_model * model, const std::string & model_path) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!request.is_object()) {
            throw std::runtime_error("request must be a JSON object");
        }
        const std::string action = json_string(request, "action");
        if (action == "state") {
            return action_state(model, model_path);
        }
        if (action == "tensors") {
            return action_tensors(model, model_path);
        }
        if (action == "read") {
            return action_read(model, model_path, request);
        }
        if (action == "op") {
            return action_op(model, model_path, request);
        }
        if (action == "restore") {
            return action_restore(model, model_path, request);
        }
        if (action == "undo") {
            return action_undo(model, model_path);
        }
        throw std::runtime_error("unknown live-weights action: " + action);
    }
};

server_live_weights::server_live_weights() : p(std::make_unique<impl>()) {}
server_live_weights::~server_live_weights() = default;

void server_live_weights::reset_state() {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->reset_state();
}

json server_live_weights::handle(const json & request, llama_model * model, const std::string & model_path) {
    return p->handle(request, model, model_path);
}
