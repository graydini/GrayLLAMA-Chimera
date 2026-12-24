// mt-kv: raw KV capture and foreign KV injection for the memory-transplant study.
//
// capture: prefill a prompt on one model and write every attention layer's K and V rows
//          (positions 0..N-1, seq 0) as float32, one file per layer, plus manifest.json
//          with token ids, token pieces (hex, for cross-tokenizer UTF-8 byte alignment)
//          and the layer shapes.
//
// inject:  prefill prompt[0..N-2] on the target model, overwrite the rows of positions
//          0..N-2 with an adapted KV directory (inject.cfg + k_lNNN.bin/v_lNNN.bin, already
//          in target dimensions and target RoPE frame), then decode prompt[N-1] at position
//          N-1.  Compares the resulting logits against the normal target run (truth) and
//          against a read/write-back control (identity).
//
// Both commands force flash attention so V is stored non-transposed:
//   row layout K/V = [n_embd_k_gqa] / [n_embd_v_gqa], heads-major, head_dim fastest.
// KV cache dtype is forced to F16 so the capture is what the model wrote.

#include "llama.h"
#include "ggml.h"
#include <array>
#include <map>
#include "llama-context.h"
#include "llama-memory.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "mt-kv: %s\n", msg.c_str());
    exit(1);
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { die("cannot open " + path); }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void write_file(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { die("cannot write " + path); }
    f.write((const char *) data, (std::streamsize) n);
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_bos) {
    int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, add_bos, true);
    if (n < 0) { n = -n; }
    std::vector<llama_token> toks(n);
    const int n2 = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), n, add_bos, true);
    if (n2 < 0) { die("tokenize failed"); }
    toks.resize(n2);
    return toks;
}

static std::string token_piece_hex(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    static const char * d = "0123456789abcdef";
    std::string o;
    if (n > 0) {
        for (int i = 0; i < n; ++i) {
            const unsigned char c = (unsigned char) buf[i];
            o.push_back(d[c >> 4]);
            o.push_back(d[c & 15]);
        }
    }
    return o;
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"') { o += "\\\""; }
        else if (c == '\\') { o += "\\\\"; }
        else if (c == '\n') { o += "\\n"; }
        else if (c == '\r') { o += "\\r"; }
        else if (c == '\t') { o += "\\t"; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else { o.push_back((char) c); }
    }
    return o;
}

static std::string pad3(int v) {
    char b[16];
    snprintf(b, sizeof(b), "%03d", v);
    return std::string(b);
}

static std::string model_meta(const llama_model * model, const char * key) {
    char buf[256];
    const int n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n < 0) { return ""; }
    return std::string(buf, (size_t) n);
}

struct layer_ref {
    llama_kv_cache * kv = nullptr;
    uint32_t il = 0;
};

// Collect every KV layer of the model, including both halves of an ISWA cache
// (mixed sliding-window / full-attention models such as Spark).
static std::vector<layer_ref> collect_layers(llama_context * ctx) {
    llama_memory_i * mem = llama_get_memory(ctx);
    std::vector<llama_kv_cache *> caches;
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        caches.push_back(kv);
    } else if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        for (llama_memory_i * sub : { iswa->get_base(), iswa->get_swa() }) {
            auto * kv = dynamic_cast<llama_kv_cache *>(sub);
            if (!kv) { die("ISWA sub-cache is not a plain llama_kv_cache"); }
            caches.push_back(kv);
        }
    } else {
        die("model memory is neither llama_kv_cache nor llama_kv_cache_iswa");
    }
    std::vector<layer_ref> out;
    for (llama_kv_cache * kv : caches) {
        for (uint32_t il : kv->get_layer_ids()) {
            out.push_back({ kv, il });
        }
    }
    std::sort(out.begin(), out.end(), [](const layer_ref & a, const layer_ref & b) { return a.il < b.il; });
    return out;
}

static uint32_t cell_for(const layer_ref & L, int pos) {
    const auto c = L.kv->cells_at(0, pos);
    if (c.size() != 1) {
        die("layer " + std::to_string(L.il) + " position " + std::to_string(pos) +
            " maps to " + std::to_string(c.size()) + " cells");
    }
    return c[0];
}

struct row_src {
    ggml_tensor * t = nullptr;
    size_t row = 0;
    size_t stride = 0;
};

static row_src make_src(ggml_tensor * t) {
    if (!t) { die("missing KV storage tensor"); }
    if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) {
        die(std::string("unsupported KV storage type ") + ggml_type_name(t->type) + " (use F16)");
    }
    return row_src { t, ggml_row_size(t->type, t->ne[0]), (size_t) t->nb[1] };
}

// read one cell row as float32
static void read_row(const row_src & s, uint32_t cell, std::vector<float> & out) {
    const int64_t ne0 = s.t->ne[0];
    out.resize((size_t) ne0);
    std::vector<uint8_t> raw(s.row);
    ggml_backend_tensor_get(s.t, raw.data(), (size_t) cell * s.stride, s.row);
    if (s.t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * h = (const ggml_fp16_t *) raw.data();
        for (int64_t j = 0; j < ne0; ++j) { out[(size_t) j] = ggml_fp16_to_fp32(h[j]); }
    } else {
        const float * f = (const float *) raw.data();
        for (int64_t j = 0; j < ne0; ++j) { out[(size_t) j] = f[j]; }
    }
}

// write one cell row from float32
static void write_row(const row_src & s, uint32_t cell, const float * src) {
    const int64_t ne0 = s.t->ne[0];
    std::vector<uint8_t> raw(s.row);
    if (s.t->type == GGML_TYPE_F16) {
        ggml_fp16_t * h = (ggml_fp16_t *) raw.data();
        for (int64_t j = 0; j < ne0; ++j) { h[j] = ggml_fp32_to_fp16(src[j]); }
    } else {
        float * f = (float *) raw.data();
        for (int64_t j = 0; j < ne0; ++j) { f[j] = src[j]; }
    }
    ggml_backend_tensor_set(s.t, raw.data(), (size_t) cell * s.stride, s.row);
}

struct attn_dump {
    std::map<std::string, std::vector<float>> data;
    std::map<std::string, std::array<int64_t, 4>> dims;
};
static attn_dump * g_attn_dump = nullptr;

static bool attn_dump_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (!t) { return false; }
    const std::string name = ggml_get_name(t);
    bool want = false;
    const size_t dash = name.find_last_of('-');
    if (dash != std::string::npos && dash + 1 < name.size()) {
        const std::string pre = name.substr(0, dash);
        bool digits = true;
        for (size_t i = dash + 1; i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') { digits = false; break; }
        }
        want = digits && (pre == "Qcur" || pre == "Qcur_rope" || pre == "kqv_out");
    }
    if (!want) { return false; }
    if (ask) { return true; }
    auto * d = (attn_dump *) user_data;
    const size_t ne = ggml_nelements(t);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) { return false; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> v(ne);
    if (t->type == GGML_TYPE_F32) {
        memcpy(v.data(), raw.data(), ne * sizeof(float));
    } else {
        const ggml_fp16_t * h = (const ggml_fp16_t *) raw.data();
        for (size_t i = 0; i < ne; ++i) { v[i] = ggml_fp16_to_fp32(h[i]); }
    }
    d->data[name] = std::move(v);
    d->dims[name] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    return true;
}

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, int n_batch, int n_ub, int n_threads) {
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = (uint32_t) n_batch;
    cp.n_ubatch = (uint32_t) n_ub;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads > 0 ? (uint32_t) n_threads : 16;
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf = true;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (g_attn_dump) {
        cp.cb_eval = attn_dump_cb;
        cp.cb_eval_user_data = g_attn_dump;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { die("failed to create context"); }
    return ctx;
}

// prefill tokens [0, n) without logits
static void prefill(llama_context * ctx, const std::vector<llama_token> & toks, int n, int n_batch) {
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (int i = 0; i < n; ) {
        const int m = std::min(n_batch, n - i);
        batch.n_tokens = m;
        for (int j = 0; j < m; ++j) {
            batch.token[j] = toks[(size_t) (i + j)];
            batch.pos[j] = i + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = false;
        }
        if (llama_decode(ctx, batch) != 0) { die("llama_decode failed (prefill)"); }
        llama_synchronize(ctx);
        i += m;
    }
    llama_batch_free(batch);
}

static std::vector<float> decode_probe(llama_context * ctx, llama_token tok, llama_pos pos, int n_vocab) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens = 1;
    b.token[0] = tok;
    b.pos[0] = pos;
    b.n_seq_id[0] = 1;
    b.seq_id[0][0] = 0;
    b.logits[0] = true;
    if (llama_decode(ctx, b) != 0) { die("llama_decode failed (probe)"); }
    llama_batch_free(b);
    llama_synchronize(ctx);
    const float * l = llama_get_logits_ith(ctx, 0);
    return std::vector<float>(l, l + n_vocab);
}

// ------------------------------------------------------------------ capture --

static int cmd_capture(int argc, char ** argv) {
    std::string model_path, prompt_path, out_dir, kv_type = "f16";
    int ngl = 0, n_threads = 0, n_batch = 2048, n_ub = 512;
    bool dump_attn = false;
    uint32_t n_ctx = 4096;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&](const char *) -> std::string {
            if (i + 1 >= argc) { die("missing value for " + a); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") { model_path = next("model"); }
        else if (a == "-p" || a == "--prompt") { prompt_path = next("prompt"); }
        else if (a == "-o" || a == "--out") { out_dir = next("out"); }
        else if (a == "--ctx") { n_ctx = (uint32_t) atoi(next("ctx").c_str()); }
        else if (a == "--ngl") { ngl = atoi(next("ngl").c_str()); }
        else if (a == "-t") { n_threads = atoi(next("t").c_str()); }
        else if (a == "-b") { n_batch = atoi(next("b").c_str()); }
        else if (a == "-ub") { n_ub = atoi(next("ub").c_str()); }
        else if (a == "--kv") { kv_type = next("kv"); }
        else if (a == "--dump-attn") { dump_attn = true; }
        else { die("unknown argument " + a); }
    }
    if (model_path.empty() || prompt_path.empty() || out_dir.empty()) {
        die("usage: mt-kv capture -m model.gguf -p prompt.txt -o out [--ctx N] [--ngl N] [-t N] [-b N] [-ub N]");
    }
    if (kv_type != "f16") { die("capture requires --kv f16"); }

    std::filesystem::create_directories(out_dir);
    const std::string prompt = read_file(prompt_path);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { die("failed to load model " + model_path); }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::vector<llama_token> toks = tokenize(vocab, prompt, true);
    const int N = (int) toks.size();
    if (N <= 1) { die("prompt produced fewer than 2 tokens"); }
    const int n_swa = llama_model_n_swa(model);
    if (n_swa > 0 && N > n_swa) {
        die("prompt is " + std::to_string(N) + " tokens; SWA model keeps at most " +
            std::to_string(n_swa) + " positions, shorten the prompt");
    }
    if ((uint32_t) N >= n_ctx) { n_ctx = (uint32_t) N + 64; }
    if (dump_attn) {
        n_batch = N > 2048 ? N : 2048;
        n_ub = n_batch;
        g_attn_dump = new attn_dump();
    }

    llama_context * ctx = make_ctx(model, n_ctx, n_batch, n_ub, n_threads);
    prefill(ctx, toks, N, n_batch);
    const std::vector<layer_ref> layers = collect_layers(ctx);
    std::vector<uint32_t> layer_ids(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) { layer_ids[i] = layers[i].il; }

    FILE * man = fopen((out_dir + "/manifest.json").c_str(), "w");
    if (!man) { die("cannot write " + out_dir + "/manifest.json"); }
    write_file(out_dir + "/prompt.bin", prompt.data(), prompt.size());

    fprintf(man, "{\n");
    fprintf(man, "  \"arch\": \"%s\",\n", model_meta(model, "general.architecture").c_str());
    fprintf(man, "  \"n_layer_kv\": %zu,\n", layer_ids.size());
    fprintf(man, "  \"n_head\": %d,\n", llama_model_n_head(model));
    fprintf(man, "  \"n_head_kv\": %d,\n", llama_model_n_head_kv(model));
    fprintf(man, "  \"n_embd\": %d,\n", llama_model_n_embd(model));
    fprintf(man, "  \"n_swa\": %d,\n", n_swa);
    fprintf(man, "  \"kv_type\": \"f16\",\n");
    fprintf(man, "  \"flash_attn\": true,\n");
    fprintf(man, "  \"prompt_len\": %d,\n", N);
    fprintf(man, "  \"tokens\": [");
    for (int i = 0; i < N; ++i) {
        fprintf(man, "%s\n    {\"pos\":%d,\"id\":%d,\"piece_hex\":\"%s\"}", i ? "," : "",
                i, (int) toks[(size_t) i], token_piece_hex(vocab, toks[(size_t) i]).c_str());
    }
    fprintf(man, "\n  ],\n");

    fprintf(man, "  \"layers\": [");
    for (size_t li = 0; li < layers.size(); ++li) {
        const uint32_t il = layers[li].il;
        const layer_ref & L = layers[li];
        ggml_tensor * kt = L.kv->get_k_storage((int32_t) il);
        ggml_tensor * vt = L.kv->get_v_storage((int32_t) il);
        const row_src ks = make_src(kt);
        const row_src vs = make_src(vt);
        const int k_dim = (int) kt->ne[0];
        const int v_dim = (int) vt->ne[0];

        std::vector<float> kb((size_t) N * (size_t) k_dim);
        std::vector<float> vb((size_t) N * (size_t) v_dim);
        std::vector<float> row;
        for (int p = 0; p < N; ++p) {
            const uint32_t cell = cell_for(L, p);
            read_row(ks, cell, row);
            memcpy(kb.data() + (size_t) p * (size_t) k_dim, row.data(), (size_t) k_dim * sizeof(float));
            read_row(vs, cell, row);
            memcpy(vb.data() + (size_t) p * (size_t) v_dim, row.data(), (size_t) v_dim * sizeof(float));
        }
        const std::string kfile = "k_l" + pad3((int) il) + ".bin";
        const std::string vfile = "v_l" + pad3((int) il) + ".bin";
        write_file(out_dir + "/" + kfile, kb.data(), kb.size() * sizeof(float));
        write_file(out_dir + "/" + vfile, vb.data(), vb.size() * sizeof(float));

        fprintf(man, "%s\n    {\"il\":%u,\"k_dim\":%d,\"v_dim\":%d,\"k_file\":\"%s\",\"v_file\":\"%s\"}",
                li ? "," : "", il, k_dim, v_dim, kfile.c_str(), vfile.c_str());
    }
    fprintf(man, "\n  ]");
    if (g_attn_dump) {
        fprintf(man, ",\n  \"attn\": [");
        bool first = true;
        for (const auto & e : g_attn_dump->data) {
            const std::string & name = e.first;
            const size_t dash = name.find_last_of('-');
            if (dash == std::string::npos) { continue; }
            const int il = atoi(name.substr(dash + 1).c_str());
            const std::string kind = name.rfind("kqv_out-", 0) == 0 ? "o" : "q";
            const std::string file = "attn_" + kind + "_l" + pad3(il) + ".bin";
            write_file(out_dir + "/" + file, e.second.data(), e.second.size() * sizeof(float));
            const auto & dm = g_attn_dump->dims[name];
            fprintf(man, "%s\n    {\"il\":%d,\"kind\":\"%s\",\"file\":\"%s\",\"name\":\"%s\",\"dims\":[%lld,%lld,%lld,%lld]}",
                    first ? "" : ",", il, kind.c_str(), file.c_str(), name.c_str(),
                    (long long) dm[0], (long long) dm[1], (long long) dm[2], (long long) dm[3]);
            first = false;
        }
        fprintf(man, "\n  ]");
    }
    fprintf(man, "\n}\n");
    fclose(man);
    if (g_attn_dump) { delete g_attn_dump; g_attn_dump = nullptr; }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf("mt-kv capture ok: %d tokens, %zu KV layers, out=%s\n", N, layer_ids.size(), out_dir.c_str());
    return 0;
}

// ------------------------------------------------------------------- inject --

struct inject_layer {
    int il = -1;
    std::string k_file;
    std::string v_file;
    int k_dim = 0;
    int v_dim = 0;
    std::vector<float> k;
    std::vector<float> v;
};

static std::vector<float> read_f32_file(const std::string & path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { die("cannot open " + path); }
    std::vector<float> out(n);
    f.read((char *) out.data(), (std::streamsize) (n * sizeof(float)));
    if ((size_t) f.gcount() != n * sizeof(float)) { die("short read " + path); }
    return out;
}

struct cmp_result {
    double kl = 0, cos = 0, maxabs = 0;
    int top1 = 0;
    double top5 = 0;
};

static cmp_result compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    const int n = (int) a.size();
    auto softmax = [&](const std::vector<float> & v) {
        std::vector<double> p((size_t) n);
        double mx = v[0];
        for (int i = 1; i < n; ++i) { if (v[i] > mx) { mx = v[i]; } }
        double sum = 0;
        for (int i = 0; i < n; ++i) { p[(size_t) i] = exp((double) v[i] - mx); sum += p[(size_t) i]; }
        for (int i = 0; i < n; ++i) { p[(size_t) i] /= sum; }
        return p;
    };
    const std::vector<double> pa = softmax(a), pb = softmax(b);
    cmp_result r;
    for (int i = 0; i < n; ++i) {
        if (pa[(size_t) i] > 0) { r.kl += pa[(size_t) i] * log(pa[(size_t) i] / std::max(pb[(size_t) i], 1e-30)); }
        r.maxabs = std::max(r.maxabs, fabs((double) a[(size_t) i] - (double) b[(size_t) i]));
    }
    double ma = 0, mb = 0, dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) { ma += a[(size_t) i]; mb += b[(size_t) i]; }
    for (int i = 0; i < n; ++i) {
        const double x = a[(size_t) i] - ma / n, y = b[(size_t) i] - mb / n;
        dot += x * y; na += x * x; nb += y * y;
    }
    r.cos = dot / (sqrt(na * nb) + 1e-12);
    auto top = [&](const std::vector<float> & v, int k) {
        std::vector<int> idx((size_t) n);
        for (int i = 0; i < n; ++i) { idx[(size_t) i] = i; }
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        idx.resize((size_t) k);
        return idx;
    };
    const auto ta = top(a, 5), tb = top(b, 5);
    r.top1 = (ta[0] == tb[0]) ? 1 : 0;
    int hit = 0;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            if (ta[(size_t) i] == tb[(size_t) j]) { hit++; break; }
        }
    }
    r.top5 = hit / 5.0;
    return r;
}

static int cmd_inject(int argc, char ** argv) {
    std::string model_path, prompt_path, kv_in, out_dir;
    int ngl = 0, n_threads = 0, n_batch = 2048, n_ub = 512;
    uint32_t n_ctx = 4096;
    bool save_logits = false;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&](const char *) -> std::string {
            if (i + 1 >= argc) { die("missing value for " + a); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") { model_path = next("model"); }
        else if (a == "-p" || a == "--prompt") { prompt_path = next("prompt"); }
        else if (a == "--kv-in") { kv_in = next("kv-in"); }
        else if (a == "-o" || a == "--out") { out_dir = next("out"); }
        else if (a == "--ctx") { n_ctx = (uint32_t) atoi(next("ctx").c_str()); }
        else if (a == "--ngl") { ngl = atoi(next("ngl").c_str()); }
        else if (a == "-t") { n_threads = atoi(next("t").c_str()); }
        else if (a == "-b") { n_batch = atoi(next("b").c_str()); }
        else if (a == "-ub") { n_ub = atoi(next("ub").c_str()); }
        else if (a == "--save-logits") { save_logits = true; }
        else { die("unknown argument " + a); }
    }
    if (model_path.empty() || prompt_path.empty() || kv_in.empty() || out_dir.empty()) {
        die("usage: mt-kv inject -m target.gguf -p prompt.txt --kv-in dir -o out [--ctx N] [--ngl N] [-t N]");
    }

    std::filesystem::create_directories(out_dir);
    const std::string prompt = read_file(prompt_path);
    const std::string cfg = read_file(kv_in + "/inject.cfg");
    std::istringstream cs(cfg);
    std::string key;
    std::vector<llama_token> want_tokens;
    std::vector<inject_layer> layers;
    while (cs >> key) {
        if (key == "tokens") {
            int n = 0;
            cs >> n;
            want_tokens.resize((size_t) n);
            for (int i = 0; i < n; ++i) {
                int t = 0;
                cs >> t;
                want_tokens[(size_t) i] = t;
            }
        } else if (key == "layer") {
            inject_layer L;
            cs >> L.il >> L.k_file >> L.v_file >> L.k_dim >> L.v_dim;
            layers.push_back(L);
        } else if (key == "end") {
            break;
        } else {
            die("bad inject.cfg key: " + key);
        }
    }
    if (want_tokens.empty() || layers.empty()) { die("inject.cfg has no tokens or layers"); }
    const int N = (int) want_tokens.size();
    if (N < 3) { die("need at least 3 tokens in inject.cfg"); }
    for (auto & L : layers) {
        L.k = read_f32_file(kv_in + "/" + L.k_file, (size_t) N * (size_t) L.k_dim);
        L.v = read_f32_file(kv_in + "/" + L.v_file, (size_t) N * (size_t) L.v_dim);
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { die("failed to load model " + model_path); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::vector<llama_token> toks = tokenize(vocab, prompt, true);
    if ((int) toks.size() != N) {
        die("target tokenizer gives " + std::to_string(toks.size()) + " tokens, inject.cfg has " + std::to_string(N));
    }
    for (int i = 0; i < N; ++i) {
        if (toks[(size_t) i] != want_tokens[(size_t) i]) {
            die("target token ids differ from inject.cfg at position " + std::to_string(i));
        }
    }
    if ((uint32_t) N >= n_ctx) { n_ctx = (uint32_t) N + 64; }

    std::string report;
    std::vector<float> log_truth, log_identity, log_trans;

    // truth: normal prefill of 0..N-2, decode token N-1 at position N-1
    {
        llama_context * ctx = make_ctx(model, n_ctx, n_batch, n_ub, n_threads);
        prefill(ctx, toks, N - 1, n_batch);
        log_truth = decode_probe(ctx, toks[(size_t) (N - 1)], N - 1, n_vocab);
        llama_free(ctx);
    }
    // identity: write the rows back unchanged
    {
        llama_context * ctx = make_ctx(model, n_ctx, n_batch, n_ub, n_threads);
        prefill(ctx, toks, N - 1, n_batch);
        for (const layer_ref & L : collect_layers(ctx)) {
            const row_src ks = make_src(L.kv->get_k_storage((int32_t) L.il));
            const row_src vs = make_src(L.kv->get_v_storage((int32_t) L.il));
            std::vector<std::vector<float>> krows((size_t) (N - 1)), vrows((size_t) (N - 1));
            std::vector<uint32_t> cells((size_t) (N - 1));
            for (int p = 0; p < N - 1; ++p) {
                cells[(size_t) p] = cell_for(L, p);
                read_row(ks, cells[(size_t) p], krows[(size_t) p]);
                read_row(vs, cells[(size_t) p], vrows[(size_t) p]);
            }
            for (int p = 0; p < N - 1; ++p) {
                write_row(ks, cells[(size_t) p], krows[(size_t) p].data());
                write_row(vs, cells[(size_t) p], vrows[(size_t) p].data());
            }
        }
        log_identity = decode_probe(ctx, toks[(size_t) (N - 1)], N - 1, n_vocab);
        llama_free(ctx);
    }
    // transplant: overwrite positions 0..N-2 with the adapted rows
    {
        llama_context * ctx = make_ctx(model, n_ctx, n_batch, n_ub, n_threads);
        prefill(ctx, toks, N - 1, n_batch);
        const std::vector<layer_ref> target_layers = collect_layers(ctx);
        if (target_layers.size() != layers.size()) {
            die("inject.cfg has " + std::to_string(layers.size()) + " layers, model has " +
                std::to_string(target_layers.size()));
        }
        for (const auto & L : layers) {
            const layer_ref * ref = nullptr;
            for (const layer_ref & R : target_layers) {
                if ((int) R.il == L.il) { ref = &R; break; }
            }
            if (!ref) { die("target model has no KV layer " + std::to_string(L.il)); }
            const row_src ks = make_src(ref->kv->get_k_storage((int32_t) L.il));
            const row_src vs = make_src(ref->kv->get_v_storage((int32_t) L.il));
            if ((int) ks.t->ne[0] != L.k_dim || (int) vs.t->ne[0] != L.v_dim) {
                die("layer " + std::to_string(L.il) + " dims do not match inject.cfg");
            }
            for (int p = 0; p < N - 1; ++p) {
                const uint32_t cell = cell_for(*ref, p);
                write_row(ks, cell, L.k.data() + (size_t) p * (size_t) L.k_dim);
                write_row(vs, cell, L.v.data() + (size_t) p * (size_t) L.v_dim);
            }
        }
        log_trans = decode_probe(ctx, toks[(size_t) (N - 1)], N - 1, n_vocab);
        llama_free(ctx);
    }

    const cmp_result ci = compare_logits(log_truth, log_identity);
    const cmp_result ct = compare_logits(log_truth, log_trans);

    FILE * rep = fopen((out_dir + "/report.json").c_str(), "w");
    if (!rep) { die("cannot write " + out_dir + "/report.json"); }
    fprintf(rep, "{\n");
    fprintf(rep, "  \"prompt_tokens\": %d,\n", N);
    fprintf(rep, "  \"injected_rows\": %d,\n", N - 1);
    fprintf(rep, "  \"layers\": %zu,\n", layers.size());
    fprintf(rep, "  \"identity_vs_truth\": {\"kl\": %.9f, \"logit_cos\": %.9f, \"maxabs\": %.9f, \"top1\": %d, \"top5\": %.4f},\n",
            ci.kl, ci.cos, ci.maxabs, ci.top1, ci.top5);
    fprintf(rep, "  \"transplant_vs_truth\": {\"kl\": %.9f, \"logit_cos\": %.9f, \"maxabs\": %.9f, \"top1\": %d, \"top5\": %.4f}\n",
            ct.kl, ct.cos, ct.maxabs, ct.top1, ct.top5);
    fprintf(rep, "}\n");
    fclose(rep);

    if (save_logits) {
        write_file(out_dir + "/logits_truth.bin", log_truth.data(), log_truth.size() * sizeof(float));
        write_file(out_dir + "/logits_identity.bin", log_identity.data(), log_identity.size() * sizeof(float));
        write_file(out_dir + "/logits_transplant.bin", log_trans.data(), log_trans.size() * sizeof(float));
    }

    printf("identity vs truth:   KL=%.6f cos=%.6f top1=%d top5=%.0f%%\n", ci.kl, ci.cos, ci.top1, ci.top5 * 100);
    printf("transplant vs truth: KL=%.6f cos=%.6f top1=%d top5=%.0f%%\n", ct.kl, ct.cos, ct.top1, ct.top5 * 100);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { die("usage: mt-kv capture|inject ..."); }
    const std::string cmd = argv[1];
    if (cmd == "capture") { return cmd_capture(argc, argv); }
    if (cmd == "inject") { return cmd_inject(argc, argv); }
    die("unknown command " + cmd);
    return 1;
}
