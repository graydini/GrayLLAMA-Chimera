// Runner-side GPU adapter apply for slot KV import.
//
// Reads a raw donor capture (mt-slot-kv export format), tokenizes its prompt with
// the loaded target model's vocab, aligns target tokens to donor rows over UTF-8
// byte ends, un-ropes donor K with the donor GGUF's RoPE spec, applies the adapter
// matrices (per layer K and V) on the GPU with ggml mul_mat, re-ropes K into the
// target layer's RoPE frame, and writes the rows into the target slot KV cache.
#pragma once

#include "mt-slot-kv.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "../../common/json.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mt_gpu_apply {


struct layer_rope {
    int n_rot = 0;
    double base = 10000.0;
    std::string type;
    int head_dim = 0;
    int n_head_kv = 0;
    bool is_swa = false;
};

struct rope_spec {
    std::string rope_type;
    int block_count = 0;
    int num_loops = 1;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    double base = 10000.0;
    int n_rot_swa = 0;
    double base_swa = 0.0;
    bool has_pattern = false;
    std::vector<int> pattern;

    layer_rope for_layer(int il) const {
        const int phys = block_count > 0 ? (il % block_count) : il;
        const bool swa = has_pattern && phys < (int) pattern.size() && pattern[phys] != 0;
        layer_rope L;
        L.is_swa = swa;
        L.n_rot = (swa && n_rot_swa > 0) ? n_rot_swa : n_rot;
        L.base = (swa && base_swa > 0.0) ? base_swa : base;
        L.type = rope_type;
        L.head_dim = head_dim;
        L.n_head_kv = n_head_kv;
        return L;
    }
};

static bool gguf_key_num(const gguf_context * g, const std::string & key, double & out) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) { return false; }
    const gguf_type t = gguf_get_kv_type(g, id);
    switch (t) {
        case GGUF_TYPE_UINT8:   out = gguf_get_val_u8(g, id); return true;
        case GGUF_TYPE_INT8:    out = gguf_get_val_i8(g, id); return true;
        case GGUF_TYPE_UINT16:  out = gguf_get_val_u16(g, id); return true;
        case GGUF_TYPE_INT16:   out = gguf_get_val_i16(g, id); return true;
        case GGUF_TYPE_UINT32:  out = gguf_get_val_u32(g, id); return true;
        case GGUF_TYPE_INT32:   out = gguf_get_val_i32(g, id); return true;
        case GGUF_TYPE_UINT64:  out = (double) gguf_get_val_u64(g, id); return true;
        case GGUF_TYPE_INT64:   out = (double) gguf_get_val_i64(g, id); return true;
        case GGUF_TYPE_FLOAT32: out = gguf_get_val_f32(g, id); return true;
        case GGUF_TYPE_FLOAT64: out = gguf_get_val_f64(g, id); return true;
        default: return false;
    }
}

static bool gguf_key_str(const gguf_context * g, const std::string & key, std::string & out) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) { return false; }
    out = gguf_get_val_str(g, id);
    return true;
}

static bool gguf_key_int_array(const gguf_context * g, const std::string & key, std::vector<int> & out) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) { return false; }
    const size_t n = gguf_get_arr_n(g, id);
    const gguf_type t = gguf_get_arr_type(g, id);
    const void * data = gguf_get_arr_data(g, id);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (t) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_BOOL: out[i] = ((const uint8_t *) data)[i] ? 1 : 0; break;
            case GGUF_TYPE_INT8: out[i] = ((const int8_t *) data)[i]; break;
            case GGUF_TYPE_UINT32: out[i] = (int) ((const uint32_t *) data)[i]; break;
            case GGUF_TYPE_INT32: out[i] = ((const int32_t *) data)[i]; break;
            default: return false;
        }
    }
    return true;
}

static bool read_rope_spec(const std::string & path, rope_spec & sp, std::string & err) {
    gguf_context * g = gguf_init_from_file(path.c_str(), gguf_init_params { true, nullptr });
    if (!g) { err = "cannot read GGUF metadata: " + path; return false; }
    std::string arch;
    if (!gguf_key_str(g, "general.architecture", arch)) {
        err = "missing general.architecture in " + path;
        gguf_free(g); return false;
    }
    if (arch == "nanbeige") { sp.rope_type = "norm"; }
    else if (arch == "spark2_5") { sp.rope_type = "neox"; }
    else { err = "unsupported architecture " + arch; gguf_free(g); return false; }
    double v = 0;
    if (!gguf_key_num(g, arch + ".block_count", v)) { err = "missing block_count"; gguf_free(g); return false; }
    sp.block_count = (int) v;
    sp.num_loops = gguf_key_num(g, arch + ".num_loops", v) ? (int) v : 1;
    if (!gguf_key_num(g, arch + ".attention.head_count_kv", v)) { err = "missing head_count_kv"; gguf_free(g); return false; }
    sp.n_head_kv = (int) v;
    if (!gguf_key_num(g, arch + ".attention.key_length", v)) { err = "missing key_length"; gguf_free(g); return false; }
    sp.head_dim = (int) v;
    if (!gguf_key_num(g, arch + ".rope.dimension_count", v)) { err = "missing rope.dimension_count"; gguf_free(g); return false; }
    sp.n_rot = (int) v;
    if (!gguf_key_num(g, arch + ".rope.freq_base", v)) { err = "missing rope.freq_base"; gguf_free(g); return false; }
    sp.base = v;
    sp.n_rot_swa = gguf_key_num(g, arch + ".rope.dimension_count_swa", v) ? (int) v : 0;
    sp.base_swa = gguf_key_num(g, arch + ".rope.freq_base_swa", v) ? v : 0.0;
    sp.has_pattern = gguf_key_int_array(g, arch + ".attention.sliding_window_pattern", sp.pattern);
    gguf_free(g);
    return true;
}

static bool read_file_string(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return false; }
    std::ostringstream ss; ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool read_f32_vec(const std::string & path, size_t n, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return false; }
    out.resize(n);
    f.read((char *) out.data(), (std::streamsize) (n * sizeof(float)));
    return (size_t) f.gcount() == n * sizeof(float);
}

static std::string hex_to_bytes(const std::string & h) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        int a = val(h[i]), b = val(h[i + 1]);
        if (a < 0 || b < 0) break;
        out.push_back((char) ((a << 4) | b));
    }
    return out;
}

static bool looks_like_control(const std::string & p) {
    if (p.empty()) return true;
    if (p.size() >= 2 && p.front() == '<' && p.back() == '>') return true;
    if (p.size() >= 2 && p.front() == '[' && p.back() == ']') return true;
    return false;
}

static bool pieces_to_spans_assign(const std::string & raw, const std::vector<std::string> & pieces,
        std::vector<int> & starts, std::vector<int> & ends) {
    starts.clear(); ends.clear();
    size_t pos = 0;
    for (const std::string & piece : pieces) {
        if (piece.empty()) { starts.push_back((int) pos); ends.push_back((int) pos); continue; }
        bool matched = false; std::string use_piece;
        if (raw.size() >= pos + piece.size() && raw.compare(pos, piece.size(), piece) == 0) {
            matched = true; use_piece = piece;
        } else if (!piece.empty() && piece[0] == ' ') {
            std::string cand1 = piece.substr(1);
            size_t q = 0; while (q < piece.size() && piece[q] == ' ') ++q;
            std::string cand2 = piece.substr(q);
            if (!cand1.empty() && raw.size() >= pos + cand1.size() && raw.compare(pos, cand1.size(), cand1) == 0) {
                matched = true; use_piece = cand1;
            } else if (!cand2.empty() && raw.size() >= pos + cand2.size() && raw.compare(pos, cand2.size(), cand2) == 0) {
                matched = true; use_piece = cand2;
            }
        }
        if (matched) {
            starts.push_back((int) pos); ends.push_back((int) (pos + use_piece.size()));
            pos += use_piece.size(); continue;
        }
        if (looks_like_control(piece)) { starts.push_back((int) pos); ends.push_back((int) pos); continue; }
        if (pos == 0 || pos == raw.size()) { starts.push_back((int) pos); ends.push_back((int) pos); continue; }
        return false;
    }
    return pos == raw.size();
}

static bool pieces_to_spans(const std::string & raw, std::vector<std::string> pieces,
        std::vector<int> & starts, std::vector<int> & ends) {
    if (!pieces_to_spans_assign(raw, pieces, starts, ends)) {
        for (std::string & p : pieces) {
            std::string q;
            for (size_t i = 0; i < p.size(); ) {
                if (i + 2 < p.size() && (unsigned char) p[i] == 0xe2 && (unsigned char) p[i + 1] == 0x96 &&
                        (unsigned char) p[i + 2] == 0x81) { q.push_back(' '); i += 3; }
                else { q.push_back(p[i]); ++i; }
            }
            p = q;
        }
        if (!pieces_to_spans_assign(raw, pieces, starts, ends)) return false;
    }
    return true;
}

static bool align_target_to_donor(const std::vector<int> & ts, const std::vector<int> & te,
        const std::vector<int> & ds, const std::vector<int> & de, std::vector<int> & out) {
    const int nd = (int) ds.size();
    std::map<int, int> exact, contains, before;
    int last = 0;
    for (int j = 0; j < nd; ++j) {
        if (de[j] <= ds[j]) continue;
        exact.emplace(de[j], j);
        for (int off = ds[j] + 1; off <= de[j]; ++off) contains.emplace(off, j);
        for (int off = ds[j]; off <= de[j]; ++off) before.emplace(off, j);
        last = j;
    }
    out.clear();
    for (size_t i = 0; i < ts.size(); ++i) {
        const int s = ts[i], e = te[i];
        int j = -1;
        if (e <= s) {
            auto it = contains.find(s);
            if (it != contains.end()) j = it->second;
            else {
                auto it2 = before.find(s);
                j = it2 != before.end() ? it2->second : last;
            }
        } else {
            auto it = exact.find(e);
            if (it != exact.end()) j = it->second;
            else {
                it = contains.find(e);
                if (it != contains.end()) j = it->second;
                else {
                    for (int off = e; off > s; --off) {
                        auto it2 = before.find(off);
                        if (it2 != before.end()) { j = it2->second; break; }
                    }
                    if (j < 0) j = last;
                }
            }
        }
        if (j < 0) j = 0;
        out.push_back(j);
    }
    return true;
}

static std::string token_piece_bytes(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n <= 0) return std::string();
    return std::string(buf, (size_t) n);
}

static void apply_rope_matrix(const std::vector<float> & x, int T, int dim,
        const std::vector<double> & pos, int n_head_kv, int hd, int n_rot, double base,
        const std::string & rtype, double sign, std::vector<float> & out) {
    out = x;
    if (n_rot <= 0) return;
    const int half = n_rot / 2;
    std::vector<double> inv((size_t) half);
    for (int i = 0; i < half; ++i) inv[(size_t) i] = pow(base, -2.0 * i / (double) n_rot);
    for (int t = 0; t < T; ++t) {
        const double p = pos[(size_t) t];
        const float * src = x.data() + (size_t) t * (size_t) dim;
        float * dst = out.data() + (size_t) t * (size_t) dim;
        for (int h = 0; h < n_head_kv; ++h) {
            const int bo = h * hd;
            for (int i = 0; i < half; ++i) {
                const double ang = p * inv[(size_t) i];
                const double c = cos(ang), s = sign * sin(ang);
                const int i0 = rtype == "neox" ? i : 2 * i;
                const int i1 = rtype == "neox" ? i + half : 2 * i + 1;
                const float x0 = src[bo + i0], x1 = src[bo + i1];
                dst[bo + i0] = (float) (x0 * c - x1 * s);
                dst[bo + i1] = (float) (x0 * s + x1 * c);
            }
        }
    }
}

struct map_mat {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w; // raw [out_dim][in_dim] row-major
    std::vector<float> b; // [out_dim]
};

struct bridge_mlp {
    bool enabled = false;
    int nkv = 8, hd = 128, hid = 32;
    // per-head raw layouts:
    // w1k/w1v [h][HID][hd], b1 [h][HID], w2k/w2v [h][hd][HID], b2k/b2v [h][hd]
    std::vector<float> w1k, w1v, b1, w2k, w2v, b2k, b2v;
};

struct map_layer {
    int donor_il = -1;
    map_mat k, v;
    bool has_bos = false;
    std::vector<float> bos_k, bos_v;
    bridge_mlp mlp;
};

static bool read_gguf_tensor_raw(const std::string & path, const gguf_context * g, const std::string & name,
        std::vector<float> & out, std::string & err) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) { err = "adapter missing tensor " + name; return false; }
    if (gguf_get_tensor_type(g, id) != GGML_TYPE_F32) {
        err = "adapter tensor not F32: " + name; return false;
    }
    const size_t sz = gguf_get_tensor_size(g, id);
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open adapter " + path; return false; }
    f.seekg((std::streamoff) off);
    out.resize(sz / 4);
    f.read((char *) out.data(), (std::streamsize) sz);
    if ((size_t) f.gcount() != sz) { err = "short read adapter tensor " + name; return false; }
    return true;
}

static bool load_adapter(const std::string & path,
        std::map<int, map_layer> & layers, std::vector<int> & target_ids, std::string & err) {
    gguf_context * g = gguf_init_from_file(path.c_str(), gguf_init_params { true, nullptr });
    if (!g) { err = "cannot open adapter GGUF " + path; return false; }
    std::string pairing_s;
    if (!gguf_key_str(g, "kv_transplant.pairing_json", pairing_s)) {
        err = "adapter missing pairing_json"; gguf_free(g); return false;
    }
    json pairing;
    try { pairing = json::parse(pairing_s); }
    catch (const std::exception & e) { err = std::string("bad pairing_json: ") + e.what(); gguf_free(g); return false; }
    std::string bridge_s;
    const bool has_bridge = gguf_key_str(g, "kv_transplant.bridge", bridge_s) && bridge_s == "mlp_silu";
    int b_nkv = 8, b_hd = 128, b_hid = 32;
    if (has_bridge) {
        double v = 0;
        if (gguf_key_num(g, "kv_transplant.bridge_nkv", v)) b_nkv = (int) v;
        if (gguf_key_num(g, "kv_transplant.bridge_hd", v)) b_hd = (int) v;
        if (gguf_key_num(g, "kv_transplant.bridge_hid", v)) b_hid = (int) v;
        if (b_nkv != 8 || b_hd != 128 || b_hid <= 0) {
            err = "unsupported bridge dims"; gguf_free(g); return false;
        }
    }
    for (const auto & entry : pairing.items()) {
        const int til = std::stoi(entry.key());
        const int dil = entry.value().get<int>();
        map_layer L;
        L.donor_il = dil;
        const std::string base = "blk." + std::to_string(til) + ".";
        if (!read_gguf_tensor_raw(path, g, base + "k.weight", L.k.w, err)) { gguf_free(g); return false; }
        if (!read_gguf_tensor_raw(path, g, base + "k.bias", L.k.b, err)) { gguf_free(g); return false; }
        if (!read_gguf_tensor_raw(path, g, base + "v.weight", L.v.w, err)) { gguf_free(g); return false; }
        if (!read_gguf_tensor_raw(path, g, base + "v.bias", L.v.b, err)) { gguf_free(g); return false; }
        L.k.out_dim = (int) L.k.b.size();
        L.k.in_dim = L.k.out_dim > 0 ? (int) (L.k.w.size() / (size_t) L.k.out_dim) : 0;
        L.v.out_dim = (int) L.v.b.size();
        L.v.in_dim = L.v.out_dim > 0 ? (int) (L.v.w.size() / (size_t) L.v.out_dim) : 0;
        if (L.k.out_dim <= 0 || L.v.out_dim <= 0 || L.k.in_dim <= 0 || L.v.in_dim != L.k.in_dim ||
                (size_t) L.k.in_dim * (size_t) L.k.out_dim != L.k.w.size()) {
            err = "bad adapter tensor dims layer " + std::to_string(til); gguf_free(g); return false;
        }
        const int64_t bk = gguf_find_tensor(g, (base + "bos_k").c_str());
        const int64_t bv = gguf_find_tensor(g, (base + "bos_v").c_str());
        if (bk >= 0 && bv >= 0) {
            if (!read_gguf_tensor_raw(path, g, base + "bos_k", L.bos_k, err)) { gguf_free(g); return false; }
            if (!read_gguf_tensor_raw(path, g, base + "bos_v", L.bos_v, err)) { gguf_free(g); return false; }
            L.has_bos = true;
        }
        if (has_bridge) {
            bridge_mlp & M = L.mlp;
            M.enabled = true; M.nkv = b_nkv; M.hd = b_hd; M.hid = b_hid;
            const size_t h = (size_t) M.hid, d = (size_t) M.hd, nk = (size_t) M.nkv;
            if (!read_gguf_tensor_raw(path, g, base + "mlp.w1k", M.w1k, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.w1v", M.w1v, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.b1", M.b1, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.w2k", M.w2k, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.w2v", M.w2v, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.b2k", M.b2k, err) ||
                    !read_gguf_tensor_raw(path, g, base + "mlp.b2v", M.b2v, err)) {
                gguf_free(g); return false;
            }
            if (M.w1k.size() != nk * h * d || M.w1v.size() != nk * h * d || M.b1.size() != nk * h ||
                    M.w2k.size() != nk * d * h || M.w2v.size() != nk * d * h ||
                    M.b2k.size() != nk * d || M.b2v.size() != nk * d) {
                err = "bad bridge tensor sizes layer " + std::to_string(til); gguf_free(g); return false;
            }
            if (L.k.out_dim != (int)(nk * d) || L.v.out_dim != (int)(nk * d)) {
                err = "bridge dims do not match base adapter layer " + std::to_string(til); gguf_free(g); return false;
            }
        }
        layers[til] = std::move(L);
        target_ids.push_back(til);
    }
    std::sort(target_ids.begin(), target_ids.end());
    gguf_free(g);
    return !layers.empty();
}

static bool gpu_map_layer(ggml_backend_t backend, const std::vector<float> & X, int Ntok, int in_dim,
        const map_mat & km, const map_mat & vm, const bridge_mlp * mlp,
        std::vector<float> & Yk, std::vector<float> & Yv, std::string & err) {
    if (X.size() != (size_t) Ntok * (size_t) in_dim) { err = "gpu map: X shape mismatch"; return false; }
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * c = ggml_init(ip);
    if (!c) { err = "gpu map: ggml_init failed"; return false; }
    ggml_tensor * twk = ggml_new_tensor_2d(c, GGML_TYPE_F32, in_dim, km.out_dim);
    ggml_tensor * twv = ggml_new_tensor_2d(c, GGML_TYPE_F32, in_dim, vm.out_dim);
    ggml_tensor * tx  = ggml_new_tensor_2d(c, GGML_TYPE_F32, in_dim, Ntok);
    ggml_tensor * yk = ggml_mul_mat(c, twk, tx);
    ggml_tensor * yv = ggml_mul_mat(c, twv, tx);
    struct wref { ggml_tensor * t; const float * data; size_t n; };
    std::vector<wref> wrefs;
    std::vector<ggml_tensor *> deltas_k, deltas_v;
    const bool use_bridge = mlp && mlp->enabled;
    if (use_bridge) {
        const int nkv = mlp->nkv, hd = mlp->hd, hid = mlp->hid;
        if (km.out_dim != nkv * hd || vm.out_dim != nkv * hd) {
            ggml_free(c); err = "gpu map: bridge dims mismatch"; return false;
        }
        auto add_w2 = [&](int ne0, int ne1, const float * ptr) -> ggml_tensor * {
            ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
            wrefs.push_back({ t, ptr, (size_t) ne0 * (size_t) ne1 });
            return t;
        };
        for (int h = 0; h < nkv; ++h) {
            ggml_tensor * tw1k = add_w2(hd, hid, mlp->w1k.data() + (size_t) h * hid * hd);
            ggml_tensor * tw1v = add_w2(hd, hid, mlp->w1v.data() + (size_t) h * hid * hd);
            ggml_tensor * tw2k = add_w2(hid, hd, mlp->w2k.data() + (size_t) h * hd * hid);
            ggml_tensor * tw2v = add_w2(hid, hd, mlp->w2v.data() + (size_t) h * hd * hid);
            ggml_tensor * tb1 = ggml_new_tensor_1d(c, GGML_TYPE_F32, hid);
            wrefs.push_back({ tb1, mlp->b1.data() + (size_t) h * hid, (size_t) hid });
            ggml_tensor * vk = ggml_cont(c, ggml_view_2d(c, yk, hd, Ntok, yk->nb[1], (size_t) h * hd * sizeof(float)));
            ggml_tensor * vv = ggml_cont(c, ggml_view_2d(c, yv, hd, Ntok, yv->nb[1], (size_t) h * hd * sizeof(float)));
            ggml_tensor * h1 = ggml_add(c, ggml_mul_mat(c, tw1k, vk), ggml_mul_mat(c, tw1v, vv));
            h1 = ggml_add(c, h1, ggml_repeat(c, tb1, h1));
            ggml_tensor * act = ggml_silu(c, h1);
            deltas_k.push_back(ggml_mul_mat(c, tw2k, act));
            deltas_v.push_back(ggml_mul_mat(c, tw2v, act));
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, backend);
    if (!buf) { ggml_free(c); err = "gpu map: alloc_ctx_tensors failed"; return false; }
    ggml_backend_tensor_set(twk, km.w.data(), 0, km.w.size() * sizeof(float));
    ggml_backend_tensor_set(twv, vm.w.data(), 0, vm.w.size() * sizeof(float));
    ggml_backend_tensor_set(tx, X.data(), 0, X.size() * sizeof(float));
    for (const auto & W : wrefs) ggml_backend_tensor_set(W.t, W.data, 0, W.n * sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, yk);
    ggml_build_forward_expand(gf, yv);
    for (size_t h = 0; h < deltas_k.size(); ++h) {
        ggml_build_forward_expand(gf, deltas_k[h]);
        ggml_build_forward_expand(gf, deltas_v[h]);
    }
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf); ggml_free(c); err = "gpu map: compute failed"; return false;
    }
    Yk.resize((size_t) Ntok * (size_t) km.out_dim);
    Yv.resize((size_t) Ntok * (size_t) vm.out_dim);
    ggml_backend_tensor_get(yk, Yk.data(), 0, Yk.size() * sizeof(float));
    ggml_backend_tensor_get(yv, Yv.data(), 0, Yv.size() * sizeof(float));
    if (use_bridge) {
        const int nkv = mlp->nkv, hd = mlp->hd;
        std::vector<float> dk((size_t) Ntok * hd), dv((size_t) Ntok * hd);
        for (int h = 0; h < nkv; ++h) {
            ggml_backend_tensor_get(deltas_k[h], dk.data(), 0, dk.size() * sizeof(float));
            ggml_backend_tensor_get(deltas_v[h], dv.data(), 0, dv.size() * sizeof(float));
            const float * bk = mlp->b2k.data() + (size_t) h * hd;
            const float * bv = mlp->b2v.data() + (size_t) h * hd;
            for (int t = 0; t < Ntok; ++t) {
                float * rk = Yk.data() + (size_t) t * (size_t) km.out_dim + (size_t) h * hd;
                float * rv = Yv.data() + (size_t) t * (size_t) vm.out_dim + (size_t) h * hd;
                for (int d = 0; d < hd; ++d) {
                    rk[d] += dk[(size_t) t * hd + d] + bk[d];
                    rv[d] += dv[(size_t) t * hd + d] + bv[d];
                }
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    for (int t = 0; t < Ntok; ++t) {
        float * rk = Yk.data() + (size_t) t * (size_t) km.out_dim;
        float * rv = Yv.data() + (size_t) t * (size_t) vm.out_dim;
        for (int o = 0; o < km.out_dim; ++o) rk[o] += km.b[(size_t) o];
        for (int o = 0; o < vm.out_dim; ++o) rv[o] += vm.b[(size_t) o];
    }
    return true;
}

static bool import_dir_apply(
        llama_context * ctx,
        int seq_id,
        const std::string & dir,
        const std::string & adapter_path,
        const std::string & donor_gguf,
        const std::string & target_gguf,
        std::vector<llama_token> & prefix_tokens,
        size_t & n_layers,
        size_t & n_bytes,
        size_t & n_gpu_layers,
        std::string & err) {
    n_gpu_layers = 0;
    std::string prompt;
    if (!read_file_string(dir + "/prompt.bin", prompt)) { err = "cannot read donor prompt.bin"; return false; }
    json man;
    try {
        std::string mtext;
        if (!read_file_string(dir + "/manifest.json", mtext)) { err = "cannot open donor manifest.json"; return false; }
        man = json::parse(mtext);
    } catch (const std::exception & e) { err = std::string("bad donor manifest: ") + e.what(); return false; }
    const int N_d = man.at("prompt_len").get<int>();
    std::vector<std::string> donor_pieces;
    for (const auto & t : man.at("tokens")) donor_pieces.push_back(hex_to_bytes(t.at("piece_hex").get<std::string>()));
    std::vector<int> d_starts, d_ends;
    if (!pieces_to_spans(prompt, donor_pieces, d_starts, d_ends)) {
        err = "donor token pieces do not map onto prompt bytes"; return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, true, true);
    if (nt < 0) nt = -nt;
    std::vector<llama_token> t_ids((size_t) nt);
    nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), t_ids.data(), nt, true, true);
    if (nt < 2) { err = "target tokenize failed or prompt too short"; return false; }
    t_ids.resize((size_t) nt);
    const int N_t = nt;
    std::vector<std::string> t_pieces;
    for (llama_token tok : t_ids) t_pieces.push_back(token_piece_bytes(vocab, tok));
    std::vector<int> t_starts, t_ends;
    if (!pieces_to_spans(prompt, t_pieces, t_starts, t_ends)) {
        err = "target token pieces do not map onto prompt bytes"; return false;
    }
    std::vector<int> align;
    if (!align_target_to_donor(t_starts, t_ends, d_starts, d_ends, align)) {
        err = "alignment failed"; return false;
    }
    const int N_p = N_t - 1;

    rope_spec d_spec, t_spec;
    if (!read_rope_spec(donor_gguf, d_spec, err)) return false;
    if (!read_rope_spec(target_gguf, t_spec, err)) return false;

    std::map<int, map_layer> adapter;
    std::vector<int> adapter_targets;
    if (!load_adapter(adapter_path, adapter, adapter_targets, err)) return false;

    std::vector<mt_slot_kv::layer_ref> target_layers;
    if (!mt_slot_kv::collect_layers(ctx, target_layers, err)) return false;
    if (target_layers.size() != adapter.size()) {
        err = "adapter has " + std::to_string(adapter.size()) + " layers, model has " +
              std::to_string(target_layers.size());
        return false;
    }
    for (const auto & R : target_layers) {
        if (adapter.find((int) R.il) == adapter.end()) {
            err = "adapter missing target layer " + std::to_string(R.il); return false;
        }
    }

    // donor capture layer metadata
    struct donor_meta { std::string k_file, v_file; int k_dim = 0, v_dim = 0; };
    std::map<int, donor_meta> dmeta;
    for (const auto & L : man.at("layers")) {
        donor_meta dm;
        dm.k_file = L.at("k_file").get<std::string>();
        dm.v_file = L.at("v_file").get<std::string>();
        dm.k_dim = L.at("k_dim").get<int>();
        dm.v_dim = L.at("v_dim").get<int>();
        dmeta[L.at("il").get<int>()] = dm;
    }
    struct donor_rows { int k_dim = 0, v_dim = 0; std::vector<float> k, v; };
    std::map<int, donor_rows> drows;
    for (const auto & R : target_layers) {
        const int dil = adapter[(int) R.il].donor_il;
        if (drows.find(dil) != drows.end()) continue;
        auto mit = dmeta.find(dil);
        if (mit == dmeta.end()) { err = "donor capture missing layer " + std::to_string(dil); return false; }
        donor_rows dr;
        dr.k_dim = mit->second.k_dim; dr.v_dim = mit->second.v_dim;
        if (!read_f32_vec(dir + "/" + mit->second.k_file, (size_t) N_d * (size_t) dr.k_dim, dr.k) ||
                !read_f32_vec(dir + "/" + mit->second.v_file, (size_t) N_d * (size_t) dr.v_dim, dr.v)) {
            err = "cannot read donor KV layer " + std::to_string(dil); return false;
        }
        drows[dil] = std::move(dr);
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) { err = "no GPU backend for in-runner KV map"; return false; }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { err = "cannot init GPU backend for in-runner KV map"; return false; }

    struct mapped_rows { int k_dim = 0, v_dim = 0; std::vector<float> k, v; };
    std::map<int, mapped_rows> mapped;
    bool ok = true;
    for (const auto & R : target_layers) {
        const int til = (int) R.il;
        const map_layer & A = adapter[til];
        const donor_rows & DR = drows[A.donor_il];
        layer_rope d_rl = d_spec.for_layer(A.donor_il);
        layer_rope t_rl = t_spec.for_layer(til);
        const int k_dim = A.k.out_dim, v_dim = A.v.out_dim, feat_dim = A.k.in_dim;
        if (DR.k_dim != d_rl.n_head_kv * d_rl.head_dim || DR.v_dim != d_rl.n_head_kv * d_rl.head_dim ||
                k_dim != t_rl.n_head_kv * t_rl.head_dim || v_dim != t_rl.n_head_kv * t_rl.head_dim) {
            err = "layer " + std::to_string(til) + " dims do not match model specs"; ok = false; break;
        }
        std::vector<float> X((size_t) N_p * (size_t) feat_dim);
        std::vector<float> dk_sel((size_t) N_p * (size_t) DR.k_dim);
        std::vector<float> dv_sel((size_t) N_p * (size_t) DR.v_dim);
        std::vector<double> dpos((size_t) N_p);
        for (int i = 0; i < N_p; ++i) {
            const int j = align[(size_t) i];
            if (j < 0 || j >= N_d) { err = "alignment index out of range"; ok = false; break; }
            dpos[(size_t) i] = (double) j;
            memcpy(dk_sel.data() + (size_t) i * DR.k_dim, DR.k.data() + (size_t) j * DR.k_dim, sizeof(float) * DR.k_dim);
            memcpy(dv_sel.data() + (size_t) i * DR.v_dim, DR.v.data() + (size_t) j * DR.v_dim, sizeof(float) * DR.v_dim);
        }
        if (!ok) break;
        std::vector<float> dk_un;
        apply_rope_matrix(dk_sel, N_p, DR.k_dim, dpos, d_rl.n_head_kv, d_rl.head_dim,
                          d_rl.n_rot, d_rl.base, d_rl.type, -1.0, dk_un);
        for (int i = 0; i < N_p; ++i) {
            float * row = X.data() + (size_t) i * feat_dim;
            memcpy(row, dk_un.data() + (size_t) i * DR.k_dim, sizeof(float) * DR.k_dim);
            memcpy(row + DR.k_dim, dv_sel.data() + (size_t) i * DR.v_dim, sizeof(float) * DR.v_dim);
        }
        std::vector<float> Yk, Yv;
        if (!gpu_map_layer(backend, X, N_p, feat_dim, A.k, A.v, A.mlp.enabled ? &A.mlp : nullptr, Yk, Yv, err)) { ok = false; break; }
        n_gpu_layers++;
        std::vector<float> Ksem = Yk;
        for (int i = 0; i < N_p; ++i) {
            const bool empty = t_ends[(size_t) i] <= t_starts[(size_t) i];
            if (empty) {
                if (!A.has_bos) { err = "empty target token but adapter has no BOS KV"; ok = false; break; }
                memcpy(Ksem.data() + (size_t) i * k_dim, A.bos_k.data(), sizeof(float) * k_dim);
                memcpy(Yv.data() + (size_t) i * v_dim, A.bos_v.data(), sizeof(float) * v_dim);
            }
        }
        if (!ok) break;
        std::vector<double> tpos((size_t) N_p);
        for (int i = 0; i < N_p; ++i) tpos[(size_t) i] = (double) i;
        std::vector<float> Krop;
        apply_rope_matrix(Ksem, N_p, k_dim, tpos, t_rl.n_head_kv, t_rl.head_dim,
                          t_rl.n_rot, t_rl.base, t_rl.type, +1.0, Krop);
        mapped[til].k_dim = k_dim; mapped[til].v_dim = v_dim;
        mapped[til].k = std::move(Krop);
        mapped[til].v = std::move(Yv);
        n_bytes += mapped[til].k.size() * sizeof(float) + mapped[til].v.size() * sizeof(float);
    }
    ggml_backend_free(backend);
    if (!ok) return false;

    // reserve prefix cells and write mapped rows
    std::vector<llama_pos> positions((size_t) N_p);
    std::vector<llama_token> prefix_toks(t_ids.begin(), t_ids.begin() + N_p);
    for (int i = 0; i < N_p; ++i) positions[(size_t) i] = (llama_pos) i;
    {
        std::vector<llama_kv_cache *> reserved;
        for (const auto & R : target_layers) {
            if (std::find(reserved.begin(), reserved.end(), R.kv) != reserved.end()) continue;
            reserved.push_back(R.kv);
            if (!R.kv->reserve_cells_import(seq_id, positions, prefix_toks, err)) return false;
        }
    }
    for (const auto & R : target_layers) {
        const int til = (int) R.il;
        const mapped_rows & M = mapped[til];
        mt_slot_kv::row_src ks, vs;
        if (!mt_slot_kv::make_src(R.kv->get_k_storage(til), ks, err) ||
                !mt_slot_kv::make_src(R.kv->get_v_storage(til), vs, err)) return false;
        if ((int) ks.t->ne[0] != M.k_dim || (int) vs.t->ne[0] != M.v_dim) {
            err = "mapped dims do not match target layer " + std::to_string(til); return false;
        }
        for (int p = 0; p < N_p; ++p) {
            uint32_t cell = 0;
            if (!mt_slot_kv::cell_for(R, seq_id, p, cell, err)) return false;
            mt_slot_kv::write_row(ks, cell, M.k.data() + (size_t) p * (size_t) M.k_dim);
            mt_slot_kv::write_row(vs, cell, M.v.data() + (size_t) p * (size_t) M.v_dim);
        }
    }
    llama_synchronize(ctx);
    prefix_tokens.assign(t_ids.begin(), t_ids.begin() + N_p);
    n_layers = target_layers.size();
    return true;
}

} // namespace mt_gpu_apply
