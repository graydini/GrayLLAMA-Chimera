// Runner/shared-server slot KV export and import for memory-transplant handoff.
//
// export: dump slot KV rows in the same capture directory format as mt-kv capture
//         (manifest.json, prompt.bin, k_lNNN.bin, v_lNNN.bin, float32) so that
//         conversion/kv_transplant.py apply can consume it directly.
// import: load a target-ready inject.cfg directory (from kv_transplant.py apply),
//         prefill the target prefix tokens 0..N-2 to allocate the slot cells, overwrite
//         those rows with the adapted KV rows, and leave the slot prompt state holding
//         the prefix tokens 0..N-2. The next request then decodes token N-1 normally.

#pragma once

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "../../src/llama-memory.h"
#include "../../src/llama-kv-cache.h"
#include "../../src/llama-kv-cache-iswa.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mt_slot_kv {

struct layer_ref {
    llama_kv_cache * kv = nullptr;
    uint32_t il = 0;
};

inline bool collect_layers(llama_context * ctx, std::vector<layer_ref> & out, std::string & err) {
    llama_memory_i * mem = llama_get_memory(ctx);
    std::vector<llama_kv_cache *> caches;
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        caches.push_back(kv);
    } else if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        for (llama_memory_i * sub : { iswa->get_base(), iswa->get_swa() }) {
            auto * kv = dynamic_cast<llama_kv_cache *>(sub);
            if (!kv) {
                err = "ISWA sub-cache is not a plain llama_kv_cache";
                return false;
            }
            caches.push_back(kv);
        }
    } else {
        err = "model memory is neither llama_kv_cache nor llama_kv_cache_iswa";
        return false;
    }
    out.clear();
    for (llama_kv_cache * kv : caches) {
        for (uint32_t il : kv->get_layer_ids()) {
            out.push_back({ kv, il });
        }
    }
    std::sort(out.begin(), out.end(), [](const layer_ref & a, const layer_ref & b) { return a.il < b.il; });
    return true;
}

inline bool cell_for(const layer_ref & L, int seq_id, int pos, uint32_t & cell, std::string & err) {
    const auto c = L.kv->cells_at(seq_id, pos);
    if (c.size() != 1) {
        err = "layer " + std::to_string(L.il) + " position " + std::to_string(pos) +
              " maps to " + std::to_string(c.size()) + " cells";
        return false;
    }
    cell = c[0];
    return true;
}

struct row_src {
    ggml_tensor * t = nullptr;
    size_t row = 0;
    size_t stride = 0;
};

inline bool make_src(ggml_tensor * t, row_src & out, std::string & err) {
    if (!t) {
        err = "missing KV storage tensor";
        return false;
    }
    if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) {
        err = std::string("unsupported KV storage type ") + ggml_type_name(t->type) + " (use F16)";
        return false;
    }
    out = row_src { t, ggml_row_size(t->type, t->ne[0]), (size_t) t->nb[1] };
    return true;
}

inline void read_row(const row_src & s, uint32_t cell, std::vector<float> & out) {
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

inline void write_row(const row_src & s, uint32_t cell, const float * src) {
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

inline bool write_file_bytes(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.write((const char *) data, (std::streamsize) n);
    return bool(f);
}

inline std::string model_meta(const llama_model * model, const char * key) {
    char buf[256];
    const int n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n < 0) { return ""; }
    return std::string(buf, (size_t) n);
}

inline std::string pad3(int v) {
    char b[16];
    snprintf(b, sizeof(b), "%03d", v);
    return std::string(b);
}

inline std::string token_piece_bytes(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n <= 0) { return ""; }
    return std::string(buf, (size_t) n);
}

inline std::string token_piece_hex(const llama_vocab * vocab, llama_token tok) {
    const std::string p = token_piece_bytes(vocab, tok);
    static const char * d = "0123456789abcdef";
    std::string o;
    for (unsigned char c : p) {
        o.push_back(d[c >> 4]);
        o.push_back(d[c & 15]);
    }
    return o;
}

inline bool export_capture(
        llama_context * ctx,
        int seq_id,
        const std::vector<llama_token> & tokens,
        const std::string & out_dir,
        size_t & n_bytes,
        std::string & err) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<layer_ref> layers;
    if (!collect_layers(ctx, layers, err)) {
        return false;
    }
    const int N = (int) tokens.size();
    if (N <= 0) {
        err = "slot prompt has no tokens";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        err = "cannot create directory " + out_dir + ": " + ec.message();
        return false;
    }

    std::string prompt_bytes;
    int32_t detok_cap = N * 16 + 256;
    prompt_bytes.resize((size_t) std::max(1, detok_cap));
    int32_t detok_n = llama_detokenize(vocab, tokens.data(), N, &prompt_bytes[0], detok_cap, false, false);
    if (detok_n < 0) {
        detok_cap = -detok_n + 64;
        prompt_bytes.resize((size_t) detok_cap);
        detok_n = llama_detokenize(vocab, tokens.data(), N, &prompt_bytes[0], detok_cap, false, false);
    }
    if (detok_n < 0) {
        err = "detokenize failed";
        return false;
    }
    prompt_bytes.resize((size_t) detok_n);
    if (!write_file_bytes(out_dir + "/prompt.bin", prompt_bytes.data(), prompt_bytes.size())) {
        err = "cannot write prompt.bin";
        return false;
    }
    n_bytes = prompt_bytes.size();

    FILE * man = fopen((out_dir + "/manifest.json").c_str(), "w");
    if (!man) {
        err = "cannot write manifest.json";
        return false;
    }
    fprintf(man, "{\n");
    fprintf(man, "  \"arch\": \"%s\",\n", model_meta(model, "general.architecture").c_str());
    fprintf(man, "  \"n_layer_kv\": %zu,\n", layers.size());
    fprintf(man, "  \"n_head\": %d,\n", llama_model_n_head(model));
    fprintf(man, "  \"n_head_kv\": %d,\n", llama_model_n_head_kv(model));
    fprintf(man, "  \"n_embd\": %d,\n", llama_model_n_embd(model));
    fprintf(man, "  \"n_swa\": %d,\n", llama_model_n_swa(model));
    fprintf(man, "  \"kv_type\": \"f16\",\n");
    fprintf(man, "  \"flash_attn\": true,\n");
    fprintf(man, "  \"prompt_len\": %d,\n", N);
    fprintf(man, "  \"tokens\": [");
    for (int i = 0; i < N; ++i) {
        fprintf(man, "%s\n    {\"pos\":%d,\"id\":%d,\"piece_hex\":\"%s\"}", i ? "," : "",
                i, (int) tokens[(size_t) i], token_piece_hex(vocab, tokens[(size_t) i]).c_str());
    }
    fprintf(man, "\n  ],\n");
    fprintf(man, "  \"layers\": [");
    for (size_t li = 0; li < layers.size(); ++li) {
        const layer_ref & L = layers[li];
        const uint32_t il = L.il;
        ggml_tensor * kt = L.kv->get_k_storage((int32_t) il);
        ggml_tensor * vt = L.kv->get_v_storage((int32_t) il);
        row_src ks, vs;
        if (!make_src(kt, ks, err) || !make_src(vt, vs, err)) {
            fclose(man);
            return false;
        }
        const int k_dim = (int) kt->ne[0];
        const int v_dim = (int) vt->ne[0];
        std::vector<float> kb((size_t) N * (size_t) k_dim);
        std::vector<float> vb((size_t) N * (size_t) v_dim);
        std::vector<float> row;
        for (int p = 0; p < N; ++p) {
            uint32_t cell = 0;
            if (!cell_for(L, seq_id, p, cell, err)) {
                fclose(man);
                return false;
            }
            read_row(ks, cell, row);
            memcpy(kb.data() + (size_t) p * (size_t) k_dim, row.data(), (size_t) k_dim * sizeof(float));
            read_row(vs, cell, row);
            memcpy(vb.data() + (size_t) p * (size_t) v_dim, row.data(), (size_t) v_dim * sizeof(float));
        }
        const std::string kfile = "k_l" + pad3((int) il) + ".bin";
        const std::string vfile = "v_l" + pad3((int) il) + ".bin";
        if (!write_file_bytes(out_dir + "/" + kfile, kb.data(), kb.size() * sizeof(float)) ||
                !write_file_bytes(out_dir + "/" + vfile, vb.data(), vb.size() * sizeof(float))) {
            fclose(man);
            err = "cannot write KV layer files";
            return false;
        }
        n_bytes += (kb.size() + vb.size()) * sizeof(float);
        fprintf(man, "%s\n    {\"il\":%u,\"k_dim\":%d,\"v_dim\":%d,\"k_file\":\"%s\",\"v_file\":\"%s\"}",
                li ? "," : "", il, k_dim, v_dim, kfile.c_str(), vfile.c_str());
    }
    fprintf(man, "\n  ]\n}\n");
    fclose(man);
    return true;
}

struct import_layer {
    int il = -1;
    std::string k_file;
    std::string v_file;
    int k_dim = 0;
    int v_dim = 0;
    std::vector<float> k;
    std::vector<float> v;
};

inline bool read_f32_file(const std::string & path, size_t n, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.resize(n);
    f.read((char *) out.data(), (std::streamsize) (n * sizeof(float)));
    return (size_t) f.gcount() == n * sizeof(float);
}

inline bool import_dir(
        llama_context * ctx,
        int seq_id,
        const std::string & dir,
        std::vector<llama_token> & prefix_tokens,
        size_t & n_layers,
        size_t & n_bytes,
        std::string & err) {
    std::ifstream cfgf(dir + "/inject.cfg");
    if (!cfgf) {
        err = "cannot open " + dir + "/inject.cfg";
        return false;
    }
    std::string key;
    std::vector<llama_token> want_tokens;
    std::vector<import_layer> layers;
    while (cfgf >> key) {
        if (key == "tokens") {
            int n = 0;
            cfgf >> n;
            if (n <= 0) {
                err = "bad token count in inject.cfg";
                return false;
            }
            want_tokens.resize((size_t) n);
            for (int i = 0; i < n; ++i) {
                int t = 0;
                cfgf >> t;
                want_tokens[(size_t) i] = t;
            }
        } else if (key == "layer") {
            import_layer L;
            cfgf >> L.il >> L.k_file >> L.v_file >> L.k_dim >> L.v_dim;
            layers.push_back(L);
        } else if (key == "end") {
            break;
        } else {
            err = "bad key in inject.cfg: " + key;
            return false;
        }
    }
    if (want_tokens.size() < 2 || layers.empty()) {
        err = "inject.cfg has no tokens or layers";
        return false;
    }
    const int N = (int) want_tokens.size();
    for (auto & L : layers) {
        if (L.k_dim <= 0 || L.v_dim <= 0) {
            err = "bad dims in inject.cfg";
            return false;
        }
        if (!read_f32_file(dir + "/" + L.k_file, (size_t) N * (size_t) L.k_dim, L.k) ||
                !read_f32_file(dir + "/" + L.v_file, (size_t) N * (size_t) L.v_dim, L.v)) {
            err = "cannot read adapted KV files for layer " + std::to_string(L.il);
            return false;
        }
        n_bytes += (L.k.size() + L.v.size()) * sizeof(float);
    }

    std::vector<layer_ref> target_layers;
    if (!collect_layers(ctx, target_layers, err)) {
        return false;
    }
    if (target_layers.size() != layers.size()) {
        err = "inject.cfg has " + std::to_string(layers.size()) + " layers, model has " +
              std::to_string(target_layers.size());
        return false;
    }
    for (const auto & L : layers) {
        const layer_ref * ref = nullptr;
        for (const layer_ref & R : target_layers) {
            if ((int) R.il == L.il) { ref = &R; break; }
        }
        if (!ref) {
            err = "target model has no KV layer " + std::to_string(L.il);
            return false;
        }
        ggml_tensor * kt = ref->kv->get_k_storage((int32_t) L.il);
        ggml_tensor * vt = ref->kv->get_v_storage((int32_t) L.il);
        if ((int) kt->ne[0] != L.k_dim || (int) vt->ne[0] != L.v_dim) {
            err = "layer " + std::to_string(L.il) + " dims do not match inject.cfg";
            return false;
        }
    }

    // Reserve the target prefix cells 0..N-2 without running a forward pass.
    const int n_prefix = N - 1;
    std::vector<llama_pos> positions((size_t) n_prefix);
    std::vector<llama_token> prefix_toks(want_tokens.begin(), want_tokens.begin() + n_prefix);
    for (int i = 0; i < n_prefix; ++i) {
        positions[(size_t) i] = (llama_pos) i;
    }
    {
        std::vector<llama_kv_cache *> reserved;
        for (const layer_ref & R : target_layers) {
            if (std::find(reserved.begin(), reserved.end(), R.kv) != reserved.end()) {
                continue;
            }
            reserved.push_back(R.kv);
            if (!R.kv->reserve_cells_import(seq_id, positions, prefix_toks, err)) {
                return false;
            }
        }
    }

    for (const auto & L : layers) {
        const layer_ref * ref = nullptr;
        for (const layer_ref & R : target_layers) {
            if ((int) R.il == L.il) { ref = &R; break; }
        }
        row_src ks, vs;
        if (!make_src(ref->kv->get_k_storage((int32_t) L.il), ks, err) ||
                !make_src(ref->kv->get_v_storage((int32_t) L.il), vs, err)) {
            return false;
        }
        for (int p = 0; p < n_prefix; ++p) {
            uint32_t cell = 0;
            if (!cell_for(*ref, seq_id, p, cell, err)) {
                return false;
            }
            write_row(ks, cell, L.k.data() + (size_t) p * (size_t) L.k_dim);
            write_row(vs, cell, L.v.data() + (size_t) p * (size_t) L.v_dim);
        }
    }
    llama_synchronize(ctx);

    prefix_tokens.assign(want_tokens.begin(), want_tokens.begin() + n_prefix);
    n_layers = layers.size();
    return true;
}

} // namespace mt_slot_kv
