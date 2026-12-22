// Native Jeveration engine for GrayLLAMA-Chimera.
//
// The backbone is run by GrayLLAMA's own llama.cpp model/context stack (GGUF + optional
// LoRA adapter), so any GGUF llama.cpp supports is a valid backbone. The Jeveration image
// head, random state, code sampling and the CLIP/TiTok decoders run as ggml graphs on the
// same ggml backends. No Python and no separate backend.

#include "engine.h"
#include "codec.h"

#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

static std::string jev_lower(std::string s) {
    for (auto & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static bool jev_reg_is_cuda(ggml_backend_dev_t dev) {
    if (!dev) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (!name) return false;
    return jev_lower(name).find("cuda") != std::string::npos;
}

static ggml_backend_t jev_make_backend(int n_gpu_layers) {
    ggml_backend_dev_t dev = nullptr;
    if (n_gpu_layers > 0) {
        for (int pass = 0; pass < 2 && !dev; ++pass) {
            if (pass == 1) ggml_backend_load_all();
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                auto t = ggml_backend_dev_type(d);
                if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && jev_reg_is_cuda(d)) {
                    dev = d;
                    break;
                }
            }
        }
    }
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) return nullptr;
    return ggml_backend_dev_init(dev, nullptr);
}

static int jev_kv_u32(const gguf_context * g, const char * key, int def) {
    int id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return (int) gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return (int) gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return (int) gguf_get_val_u64(g, id);
        default: return def;
    }
}

// read a single F32 (or Q8_0) tensor from a GGUF file on the host
static bool jev_read_host_tensor(const std::string & path, const char * name, std::vector<float> & out, std::string & err) {
    ggml_context * ctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ false, /*ctx*/ &ctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g || !ctx) {
        if (g) gguf_free(g);
        if (ctx) ggml_free(ctx);
        err = "cannot read GGUF " + path;
        return false;
    }
    ggml_tensor * t = ggml_get_tensor(ctx, name);
    if (!t) {
        gguf_free(g);
        ggml_free(ctx);
        err = std::string("missing tensor ") + name + " in " + path;
        return false;
    }
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, n * sizeof(float));
    } else if (t->type == GGML_TYPE_Q8_0) {
        const uint8_t * raw = (const uint8_t *) t->data;
        const size_t nblocks = n / 32;
        for (size_t b = 0; b < nblocks; ++b) {
            const uint8_t * blk = raw + b * 34;
            ggml_fp16_t h;
            std::memcpy(&h, blk, 2);
            const float d = ggml_fp16_to_fp32(h);
            const int8_t * qs = (const int8_t *) (blk + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
        }
    } else {
        gguf_free(g);
        ggml_free(ctx);
        err = std::string("unsupported type for host read of ") + name;
        return false;
    }
    gguf_free(g);
    ggml_free(ctx);
    return true;
}

// ---------------------------------------------------------------------------
// GGUF weight files
// ---------------------------------------------------------------------------

struct jev_gguf_weights {
    gguf_context * gctx = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> map;
};

static void jev_gguf_weights_free(jev_gguf_weights & wf) {
    if (wf.buf) ggml_backend_buffer_free(wf.buf);
    if (wf.wctx) ggml_free(wf.wctx);
    if (wf.gctx) gguf_free(wf.gctx);
    wf = {};
}

static bool jev_gguf_weights_load(ggml_backend_t backend, const std::string & path,
                                  const char * kind, jev_gguf_weights & wf, std::string & err) {
    ggml_context * wctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ &wctx };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        err = std::string("cannot load ") + kind + " GGUF " + path;
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!buf) {
        gguf_free(gctx);
        ggml_free(wctx);
        err = std::string("cannot allocate ") + kind + " weights";
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        ggml_backend_buffer_free(buf);
        gguf_free(gctx);
        ggml_free(wctx);
        err = "cannot open " + path;
        return false;
    }
    bool ok = true;
    const int n = gguf_get_n_tensors(gctx);
    for (int i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(wctx, name);
        if (!t) {
            err = std::string(kind) + " tensor missing in context: " + name;
            ok = false;
            break;
        }
        const size_t off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, i);
        const size_t nbytes = ggml_nbytes(t);
#ifdef _WIN32
        if (_fseeki64(f, (__int64) off, SEEK_SET) != 0) {
#else
        if (fseeko(f, (off_t) off, SEEK_SET) != 0) {
#endif
            ok = false;
            break;
        }
        if (ggml_backend_buffer_is_host(buf)) {
            if (std::fread(t->data, 1, nbytes, f) != nbytes) {
                ok = false;
                break;
            }
        } else {
            std::vector<uint8_t> tmp(nbytes);
            if (std::fread(tmp.data(), 1, nbytes, f) != nbytes) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        }
    }
    std::fclose(f);
    if (!ok) {
        ggml_backend_buffer_free(buf);
        gguf_free(gctx);
        ggml_free(wctx);
        if (err.empty()) err = std::string("failed reading ") + kind + " tensor data";
        return false;
    }
    wf.gctx = gctx;
    wf.wctx = wctx;
    wf.buf = buf;
    wf.map.clear();
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
        wf.map[t->name] = t;
    }
    return true;
}

// ---------------------------------------------------------------------------
// engine state
// ---------------------------------------------------------------------------

struct jev_engine {
    ggml_backend_t backend = nullptr;
    jev_gguf_weights head;
    jev_gguf_weights bridge;
    int backbone_width = 0;
    bool bridge_loaded = false;

    int n_codes = 128;
    int code_dim = 64;
    int codebook_size = 8192;
    int hidden = 2560;
    int head_width = 2048;
    int head_depth = 8;
    int head_heads = 16;
    int cond_dim = 512;
    int time_dim = 256;
    float mask_prob = 0.6f;
    float state_noise = 0.1f;

    std::vector<float> codebook_std; // [8192, 64] row-major
    std::vector<float> mask_emb;     // [64]

    llama_model * model = nullptr;
    bool owns_model = false;
    llama_context * ctx = nullptr;
    llama_adapter_lora * adapter = nullptr;
    llama_batch_ext * batch = nullptr;
    int n_ctx = 2048;
    int kv_cells = 0; // tokens currently held in ctx's KV cache (kept across requests when keep_tokens)
    mtmd_context * mctx = nullptr;

    jev_codec * codec = nullptr;

    ggml_tensor * w(const std::string & name) const {
        auto it = head.map.find(name);
        return it == head.map.end() ? nullptr : it->second;
    }

    ggml_tensor * bw(const std::string & name) const {
        auto it = bridge.map.find(name);
        return it == bridge.map.end() ? nullptr : it->second;
    }
};

// ---------------------------------------------------------------------------
// ggml graph scratch
// ---------------------------------------------------------------------------

struct jev_scratch {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_backend_t backend = nullptr;
};

static bool jev_graph_begin(jev_scratch & g, ggml_backend_t backend) {
    ggml_init_params p = { 64u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(p);
    if (!g.ctx) return false;
    g.gf = ggml_new_graph_custom(g.ctx, 65536, false);
    if (!g.gf) {
        ggml_free(g.ctx);
        g.ctx = nullptr;
        return false;
    }
    g.backend = backend;
    g.allocr = nullptr;
    return true;
}

static bool jev_graph_alloc(jev_scratch & g) {
    g.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g.backend));
    if (!g.allocr) return false;
    return ggml_gallocr_alloc_graph(g.allocr, g.gf);
}

static bool jev_graph_run(jev_scratch & g) {
    return ggml_backend_graph_compute(g.backend, g.gf) == GGML_STATUS_SUCCESS;
}

static void jev_graph_end(jev_scratch & g) {
    if (g.allocr) ggml_gallocr_free(g.allocr);
    if (g.ctx) ggml_free(g.ctx);
    g.allocr = nullptr;
    g.ctx = nullptr;
}

static ggml_tensor * jev_lin(ggml_context * ctx, ggml_tensor * x, ggml_tensor * W, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, W, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// ---------------------------------------------------------------------------
// random state + sinusoidal features
// ---------------------------------------------------------------------------

static void jev_sinusoid(float t, int dim, std::vector<float> & out) {
    const int half = dim / 2;
    out.resize(dim);
    for (int i = 0; i < half; ++i) {
        const float freq = std::exp(-std::log(10000.0f) * (float) i / (float) half);
        const float ang = t * freq;
        out[i] = std::sin(ang);
        out[i + half] = std::cos(ang);
    }
}

bool jev_engine_sample_state(jev_engine * e, uint64_t seed, float * out_state_128x64, float & out_t, std::string & err) {
    if (!e || out_state_128x64 == nullptr) {
        err = "null state request";
        return false;
    }
    const int N = e->n_codes;
    const int C = e->code_dim;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, e->codebook_size - 1);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    const float keep = std::sqrt(1.0f - e->state_noise * e->state_noise);
    const float noise = e->state_noise;
    int n_masked = 0;
    for (int i = 0; i < N; ++i) {
        const bool masked = uni(rng) < e->mask_prob;
        if (masked) ++n_masked;
        const int code = pick(rng);
        const float * row = masked ? e->mask_emb.data() : &e->codebook_std[(size_t) code * C];
        float * dst = out_state_128x64 + (size_t) i * C;
        for (int d = 0; d < C; ++d) {
            dst[d] = keep * row[d] + noise * nrm(rng);
        }
    }
    out_t = (float) n_masked / (float) N;
    return true;
}

// ---------------------------------------------------------------------------
// tail embeddings: z_in(state) + z_pos + t_mlp(t) + h_mlp(0)
// ---------------------------------------------------------------------------

bool jev_engine_tail_embed(jev_engine * e, const float * state_128x64, float t,
                           float * out_tail_128x2560, std::string & err) {
    if (!e || !state_128x64 || !out_tail_128x2560) {
        err = "null tail request";
        return false;
    }
    const int N = e->n_codes;
    const int C = e->code_dim;
    const int H = e->hidden;
    const int F = e->time_dim;

    std::vector<float> sin_t, sin_zero;
    jev_sinusoid(t, F, sin_t);
    jev_sinusoid(0.0f, F, sin_zero);

    jev_scratch g;
    if (!jev_graph_begin(g, e->backend)) {
        err = "graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;
    ggml_tensor * state_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N);
    ggml_tensor * st_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, 1);
    ggml_tensor * s0_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, 1);
    ggml_set_input(state_in);
    ggml_set_input(st_in);
    ggml_set_input(s0_in);

    auto time_mlp = [&](ggml_tensor * sin, const char * prefix) -> ggml_tensor * {
        ggml_tensor * x = jev_lin(ctx, sin,
                                  e->w(std::string(prefix) + ".0.weight"),
                                  e->w(std::string(prefix) + ".0.bias"));
        x = ggml_silu(ctx, x);
        return jev_lin(ctx, x,
                       e->w(std::string(prefix) + ".2.weight"),
                       e->w(std::string(prefix) + ".2.bias"));
    };
    ggml_tensor * tt = time_mlp(st_in, "head.t_mlp");
    ggml_tensor * th = time_mlp(s0_in, "head.h_mlp");
    ggml_tensor * tc = ggml_add(ctx, tt, th); // [H, 1]

    ggml_tensor * z = jev_lin(ctx, state_in, e->w("head.z_in.weight"), e->w("head.z_in.bias")); // [H, 128]
    z = ggml_add(ctx, z, e->w("head.z_pos"));
    z = ggml_add(ctx, z, tc);
    ggml_build_forward_expand(g.gf, z);

    if (!jev_graph_alloc(g)) {
        jev_graph_end(g);
        err = "tail graph alloc failed";
        return false;
    }
    ggml_backend_tensor_set(state_in, state_128x64, 0, (size_t) N * C * sizeof(float));
    ggml_backend_tensor_set(st_in, sin_t.data(), 0, (size_t) F * sizeof(float));
    ggml_backend_tensor_set(s0_in, sin_zero.data(), 0, (size_t) F * sizeof(float));
    if (!jev_graph_run(g)) {
        jev_graph_end(g);
        err = "tail graph compute failed";
        return false;
    }
    ggml_backend_tensor_get(z, out_tail_128x2560, 0, (size_t) N * H * sizeof(float));
    jev_graph_end(g);
    return true;
}

// ---------------------------------------------------------------------------
// image head: hidden -> u -> code logits
// ---------------------------------------------------------------------------

bool jev_engine_head_logits(jev_engine * e, const float * hq_128x2560, const float * state_128x64,
                            float t, float * out_logits_128x8192, std::string & err) {
    if (!e || !hq_128x2560 || !state_128x64 || !out_logits_128x8192) {
        err = "null head request";
        return false;
    }
    const int N = e->n_codes;
    const int C = e->code_dim;
    const int H = e->hidden;
    const int W = e->head_width;
    const int NH = e->head_heads;
    const int HD = W / NH;
    const int F = e->time_dim;
    const int K = e->codebook_size;

    std::vector<float> sin_t, sin_zero, sin_one;
    jev_sinusoid(t, F, sin_t);
    jev_sinusoid(0.0f, F, sin_zero);
    jev_sinusoid(1.0f, F, sin_one);
    std::vector<float> c_in(5 * F);
    std::memcpy(c_in.data() + 0 * F, sin_t.data(), F * sizeof(float));
    std::memcpy(c_in.data() + 1 * F, sin_zero.data(), F * sizeof(float));
    std::memcpy(c_in.data() + 2 * F, sin_zero.data(), F * sizeof(float));
    std::memcpy(c_in.data() + 3 * F, sin_zero.data(), F * sizeof(float));
    std::memcpy(c_in.data() + 4 * F, sin_one.data(), F * sizeof(float));

    jev_scratch g;
    if (!jev_graph_begin(g, e->backend)) {
        err = "graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;
    ggml_tensor * hq_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, N);
    ggml_tensor * state_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N);
    ggml_tensor * cin_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5 * F, 1);
    ggml_set_input(hq_in);
    ggml_set_input(state_in);
    ggml_set_input(cin_in);

    ggml_tensor * x = ggml_add(ctx,
        jev_lin(ctx, hq_in, e->w("head.inp.weight"), e->w("head.inp.bias")),
        jev_lin(ctx, state_in, e->w("head.zin.weight"), e->w("head.zin.bias")));
    x = ggml_add(ctx, x, e->w("head.pos")); // [W, N]

    ggml_tensor * c0 = jev_lin(ctx, cin_in, e->w("head.cond.0.weight"), e->w("head.cond.0.bias"));
    ggml_tensor * cs = ggml_silu(ctx, c0);
    ggml_tensor * c = jev_lin(ctx, cs, e->w("head.cond.2.weight"), e->w("head.cond.2.bias")); // [CD, 1]

    auto chunk = [&](ggml_tensor * a, int width, int idx) -> ggml_tensor * {
        return ggml_view_2d(ctx, a, width, 1, (size_t) width * sizeof(float), (size_t) idx * width * sizeof(float));
    };
    // (1 + scale) * h + shift without scalar constants: h*scale + h + shift
    auto modulate = [&](ggml_tensor * h, ggml_tensor * sc, ggml_tensor * sh) -> ggml_tensor * {
        return ggml_add(ctx, ggml_add(ctx, ggml_mul(ctx, h, sc), h), sh);
    };

    ggml_tensor * c_silu = ggml_silu(ctx, c);
    for (int il = 0; il < e->head_depth; ++il) {
        const std::string p = "head.blocks." + std::to_string(il) + ".";
        ggml_tensor * ada = jev_lin(ctx, c_silu, e->w(p + "ada.weight"), e->w(p + "ada.bias")); // [6W,1]
        ggml_tensor * sh1 = chunk(ada, W, 0);
        ggml_tensor * sc1 = chunk(ada, W, 1);
        ggml_tensor * g1  = chunk(ada, W, 2);
        ggml_tensor * sh2 = chunk(ada, W, 3);
        ggml_tensor * sc2 = chunk(ada, W, 4);
        ggml_tensor * g2  = chunk(ada, W, 5);

        ggml_tensor * h = modulate(ggml_norm(ctx, x, 1e-6f), sc1, sh1);
        ggml_tensor * qkv = jev_lin(ctx, h, e->w(p + "qkv.weight"), e->w(p + "qkv.bias")); // [3W, N]
        ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, W, N, qkv->nb[1], 0));
        ggml_tensor * k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, W, N, qkv->nb[1], (size_t) W * sizeof(float)));
        ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, W, N, qkv->nb[1], (size_t) 2 * W * sizeof(float)));
        q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, HD, NH, N), 0, 2, 1, 3); // [HD, N, NH]
        k = ggml_permute(ctx, ggml_reshape_3d(ctx, k, HD, NH, N), 0, 2, 1, 3);
        v = ggml_permute(ctx, ggml_reshape_3d(ctx, v, HD, NH, N), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, k, q); // [N, N, NH]
        kq = ggml_scale(ctx, kq, 1.0f / std::sqrt((float) HD));
        kq = ggml_soft_max(ctx, kq);
        ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, v)); // [N, HD, NH]
        ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq); // [HD, N, NH]
        kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);     // [HD, NH, N]
        kqv = ggml_reshape_2d(ctx, ggml_cont(ctx, kqv), W, N);
        ggml_tensor * attn = jev_lin(ctx, kqv, e->w(p + "proj.weight"), e->w(p + "proj.bias"));
        x = ggml_add(ctx, x, ggml_mul(ctx, attn, g1));

        ggml_tensor * h2 = modulate(ggml_norm(ctx, x, 1e-6f), sc2, sh2);
        ggml_tensor * m = jev_lin(ctx, h2, e->w(p + "mlp.0.weight"), e->w(p + "mlp.0.bias"));
        m = ggml_gelu(ctx, m);
        m = jev_lin(ctx, m, e->w(p + "mlp.2.weight"), e->w(p + "mlp.2.bias"));
        x = ggml_add(ctx, x, ggml_mul(ctx, m, g2));
    }

    ggml_tensor * ada_f = jev_lin(ctx, c_silu, e->w("head.ada_f.weight"), e->w("head.ada_f.bias")); // [2W,1]
    ggml_tensor * shf = chunk(ada_f, W, 0);
    ggml_tensor * scf = chunk(ada_f, W, 1);
    ggml_tensor * u = modulate(ggml_norm(ctx, x, 1e-6f), scf, shf); // [W, N]

    ggml_tensor * proj = jev_lin(ctx, u, e->w("head.out.weight"), e->w("head.out.bias")); // [C, N]
    ggml_tensor * logits = jev_lin(ctx, proj, e->w("head.code_head.weight"), e->w("head.code_head.bias"));
    logits = ggml_add(ctx, logits, jev_lin(ctx, u, e->w("head.code_wide.weight"), e->w("head.code_wide.bias")));
    ggml_build_forward_expand(g.gf, logits);

    if (!jev_graph_alloc(g)) {
        jev_graph_end(g);
        err = "head graph alloc failed";
        return false;
    }
    ggml_backend_tensor_set(hq_in, hq_128x2560, 0, (size_t) N * H * sizeof(float));
    ggml_backend_tensor_set(state_in, state_128x64, 0, (size_t) N * C * sizeof(float));
    ggml_backend_tensor_set(cin_in, c_in.data(), 0, c_in.size() * sizeof(float));
    if (!jev_graph_run(g)) {
        jev_graph_end(g);
        err = "head graph compute failed";
        return false;
    }
    ggml_backend_tensor_get(logits, out_logits_128x8192, 0, (size_t) N * K * sizeof(float));
    jev_graph_end(g);
    return true;
}

// ---------------------------------------------------------------------------
// load / free
// ---------------------------------------------------------------------------

static bool jev_load_head(jev_engine * e, const std::string & path, std::string & err) {
    if (!jev_gguf_weights_load(e->backend, path, "head", e->head, err)) {
        return false;
    }
    gguf_context * gctx = e->head.gctx;
    e->n_codes       = jev_kv_u32(gctx, "jeveration.n_codes", 128);
    e->code_dim      = jev_kv_u32(gctx, "jeveration.code_dim", 64);
    e->codebook_size = jev_kv_u32(gctx, "jeveration.codebook_size", 8192);
    e->hidden        = jev_kv_u32(gctx, "jeveration.hidden", 2560);
    e->head_width    = jev_kv_u32(gctx, "jeveration.head_width", 2048);
    e->head_depth    = jev_kv_u32(gctx, "jeveration.head_depth", 8);
    e->head_heads    = jev_kv_u32(gctx, "jeveration.head_heads", 16);
    e->cond_dim      = jev_kv_u32(gctx, "jeveration.cond_dim", 512);
    e->time_dim      = jev_kv_u32(gctx, "jeveration.time_dim", 256);
    return true;
}

static bool jev_file_exists(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

jev_engine * jev_engine_load(const jev_engine_params & p, std::string & err) {
    err.clear();
    jev_engine * e = new jev_engine();
    e->n_ctx = p.n_ctx > 0 ? p.n_ctx : 2048;
    e->mctx = p.mctx;

    std::string missing;
    auto need_file = [&](const std::string & path) {
        if (!jev_file_exists(path)) {
            if (!missing.empty()) missing += ", ";
            missing += path;
        }
    };
    need_file(p.head_gguf);
    need_file(p.codec_gguf);
    need_file(p.clip_dir + "/vocab.json");
    need_file(p.clip_dir + "/merges.txt");
    if (!p.lora_gguf.empty() && !std::getenv("JEV_NO_LORA")) {
        need_file(p.lora_gguf);
    }
    if (!missing.empty()) {
        err = "Jeveration image generation needs missing files: " + missing +
              ". On the server host run scripts/download-jeveration.sh to download the Jeveration parts (not Qwen) and build them, then retry.";
        jev_engine_free(e);
        return nullptr;
    }

    e->backend = jev_make_backend(p.n_gpu_layers);
    if (!e->backend) {
        err = "no ggml backend available";
        jev_engine_free(e);
        return nullptr;
    }
    if (!jev_load_head(e, p.head_gguf, err)) {
        jev_engine_free(e);
        return nullptr;
    }
    for (const char * t : { "head.z_in.weight", "head.z_in.bias", "head.z_pos", "head.mask_emb",
                            "head.t_mlp.0.weight", "head.t_mlp.0.bias", "head.t_mlp.2.weight", "head.t_mlp.2.bias",
                            "head.h_mlp.0.weight", "head.h_mlp.0.bias", "head.h_mlp.2.weight", "head.h_mlp.2.bias",
                            "head.cond.0.weight", "head.cond.0.bias", "head.cond.2.weight", "head.cond.2.bias",
                            "head.inp.weight", "head.inp.bias", "head.zin.weight", "head.zin.bias", "head.pos",
                            "head.ada_f.weight", "head.ada_f.bias", "head.out.weight", "head.out.bias",
                            "head.code_head.weight", "head.code_head.bias", "head.code_wide.weight", "head.code_wide.bias" }) {
        if (!e->w(t)) {
            err = std::string("missing head tensor ") + t;
            jev_engine_free(e);
            return nullptr;
        }
    }
    for (int i = 0; i < e->head_depth; ++i) {
        const std::string b = "head.blocks." + std::to_string(i) + ".";
        for (const char * s : { "qkv.weight", "qkv.bias", "proj.weight", "proj.bias", "mlp.0.weight", "mlp.0.bias",
                                "mlp.2.weight", "mlp.2.bias", "ada.weight", "ada.bias" }) {
            if (!e->w(b + s)) {
                err = "missing head tensor " + b + s;
                jev_engine_free(e);
                return nullptr;
            }
        }
    }

    // constants needed on the host: codebook stats, mask embedding, codebook
    std::vector<float> lat_mean, lat_std, codebook;
    if (!jev_read_host_tensor(p.head_gguf, "head.lat_mean", lat_mean, err) ||
        !jev_read_host_tensor(p.head_gguf, "head.lat_std", lat_std, err) ||
        !jev_read_host_tensor(p.codec_gguf, "codec.codebook", codebook, err) ||
        !jev_read_host_tensor(p.head_gguf, "head.mask_emb", e->mask_emb, err)) {
        jev_engine_free(e);
        return nullptr;
    }
    const int C = e->code_dim;
    const int K = e->codebook_size;
    if ((int) lat_mean.size() != C || (int) lat_std.size() != C || (int) codebook.size() != K * C) {
        err = "codebook / latent stats size mismatch";
        jev_engine_free(e);
        return nullptr;
    }
    e->codebook_std.resize((size_t) K * C);
    for (size_t i = 0; i < (size_t) K * C; ++i) {
        // the Python reference rounds the codebook to half precision first
        const float cb = ggml_fp16_to_fp32(ggml_fp32_to_fp16(codebook[i]));
        e->codebook_std[i] = (cb - lat_mean[i % C]) / lat_std[i % C];
    }

    jev_codec_params cp;
    cp.codec_gguf = p.codec_gguf;
    cp.clip_dir = p.clip_dir;
    cp.n_gpu_layers = p.n_gpu_layers;
    cp.n_threads = p.n_threads;
    e->codec = jev_codec_load(cp, err);
    if (!e->codec) {
        jev_engine_free(e);
        return nullptr;
    }

    // backbone through GrayLLAMA's llama.cpp engine: either the model already loaded by
    // llama-server (shared_model) or one loaded here for standalone/test use
    if (p.shared_model) {
        e->model = p.shared_model;
        e->owns_model = false;
    } else {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = p.n_gpu_layers;
        e->model = llama_model_load_from_file(p.backbone_gguf.c_str(), mp);
        if (!e->model) {
            err = "cannot load backbone GGUF " + p.backbone_gguf;
            jev_engine_free(e);
            return nullptr;
        }
        e->owns_model = true;
    }
    const int n_embd = llama_model_n_embd(e->model);
    e->backbone_width = n_embd;
    if (n_embd == e->hidden) {
        if (!p.lora_gguf.empty() && !std::getenv("JEV_NO_LORA")) {
            e->adapter = llama_adapter_lora_init(e->model, p.lora_gguf.c_str());
            if (!e->adapter) {
                fprintf(stderr, "[jeveration] warning: LoRA adapter '%s' is not compatible with this backbone; running without it\n", p.lora_gguf.c_str());
            }
        }
    } else {
        if (!p.lora_gguf.empty() && !std::getenv("JEV_NO_LORA")) {
            fprintf(stderr, "[jeveration] warning: backbone width %d differs from head width %d; skipping Qwen LoRA adapter\n", n_embd, e->hidden);
        }
        if (!p.bridge_gguf.empty()) {
            if (!jev_gguf_weights_load(e->backend, p.bridge_gguf, "bridge", e->bridge, err)) {
                jev_engine_free(e);
                return nullptr;
            }
            ggml_tensor * tail_w = e->bw("bridge.tail.weight");
            ggml_tensor * out_w  = e->bw("bridge.out.weight");
            if (!tail_w || !out_w) {
                err = "bridge GGUF is missing bridge.tail.weight or bridge.out.weight";
                jev_engine_free(e);
                return nullptr;
            }
            if (tail_w->ne[0] != e->hidden || tail_w->ne[1] != n_embd ||
                out_w->ne[0] != n_embd || out_w->ne[1] != e->hidden) {
                err = "bridge GGUF tensor shapes do not match backbone width " + std::to_string(n_embd) +
                      " and head width " + std::to_string(e->hidden);
                jev_engine_free(e);
                return nullptr;
            }
            ggml_tensor * tb = e->bw("bridge.tail.bias");
            ggml_tensor * ob = e->bw("bridge.out.bias");
            if ((tb && (int) ggml_nelements(tb) != n_embd) || (ob && (int) ggml_nelements(ob) != e->hidden)) {
                err = "bridge GGUF bias shape mismatch";
                jev_engine_free(e);
                return nullptr;
            }
            e->bridge_loaded = true;
            fprintf(stderr, "[jeveration] loaded hidden bridge %s (%d -> %d -> %d)\n",
                    p.bridge_gguf.c_str(), e->hidden, n_embd, e->hidden);
        } else {
            fprintf(stderr, "[jeveration] warning: no bridge GGUF for backbone width %d (head expects %d); using dimension pad/truncate fallback\n",
                    n_embd, e->hidden);
        }
    }
    llama_context_params lcp = llama_context_default_params();
    lcp.n_ctx = (uint32_t) e->n_ctx;
    lcp.n_batch = 512;
    lcp.n_ubatch = 512;
    lcp.n_seq_max = 1;
    lcp.n_threads = p.n_threads;
    lcp.n_threads_batch = p.n_threads;
    lcp.embeddings = true;
    lcp.embeddings_only = true;
    lcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    e->ctx = llama_init_from_model(e->model, lcp);
    if (!e->ctx) {
        err = "cannot create llama context";
        jev_engine_free(e);
        return nullptr;
    }
    if (e->adapter) {
        llama_adapter_lora * arr[1] = { e->adapter };
        float scales[1] = { 1.0f };
        if (const char * ls = std::getenv("JEV_LORA_SCALE")) scales[0] = std::strtof(ls, nullptr);
        int lrc = llama_set_adapters_lora(e->ctx, arr, 1, scales);
        if (lrc != 0) {
            fprintf(stderr, "[jeveration] warning: failed to apply LoRA adapter; running without it\n");
        }
    }
    e->batch = llama_batch_ext_init(e->ctx);
    if (!e->batch) {
        err = "cannot create llama batch";
        jev_engine_free(e);
        return nullptr;
    }
    return e;
}

void jev_engine_free(jev_engine * e) {
    if (!e) return;
    if (e->batch) llama_batch_ext_free(e->batch);
    if (e->ctx) llama_free(e->ctx);
    if (e->adapter) llama_adapter_lora_free(e->adapter);
    if (e->owns_model && e->model) llama_model_free(e->model);
    if (e->codec) jev_codec_free(e->codec);
    jev_gguf_weights_free(e->bridge);
    jev_gguf_weights_free(e->head);
    if (e->backend) ggml_backend_free(e->backend);
    delete e;
}

// ---------------------------------------------------------------------------
// prompt handling (chat template + tokenizer through llama.cpp)
// ---------------------------------------------------------------------------

static bool jev_tokenize(llama_model * model, const std::string & text, bool parse_special,
                         std::vector<llama_token> & out, std::string & err) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, false, parse_special);
    if (n < 0) n = -n;
    out.resize((size_t) n + 8);
    n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, parse_special);
    if (n < 0) {
        err = "tokenize failed";
        return false;
    }
    out.resize((size_t) n);
    return true;
}

static bool jev_build_prompt_tokens(jev_engine * e, const std::string & prompt,
                                    std::vector<llama_token> & out, std::string & err) {
    // Match the reference prompt path: format the backbone's own chat template with a marker where
    // the prompt goes, tokenize head/tail separately, cut the prompt to 128 tokens, then join.
    const std::string marker = "@@JEV_PROMPT@@";
    common_chat_templates_ptr tmpls = common_chat_templates_init(e->model, "");
    common_chat_templates_inputs in;
    common_chat_msg msg;
    msg.role = "user";
    msg.content = "Generate an image: " + marker;
    in.messages.push_back(msg);
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.enable_thinking = false;
    common_chat_params cp = common_chat_templates_apply(tmpls.get(), in);
    std::string formatted = cp.prompt.str();
    size_t pos = formatted.find(marker);
    if (pos == std::string::npos) {
        err = "chat template did not keep the prompt marker";
        return false;
    }
    const std::string head = formatted.substr(0, pos);
    const std::string tail = formatted.substr(pos + marker.size());
    std::vector<llama_token> head_toks, prompt_toks, tail_toks;
    if (!jev_tokenize(e->model, head, true, head_toks, err) ||
        !jev_tokenize(e->model, prompt, true, prompt_toks, err) ||
        !jev_tokenize(e->model, tail, true, tail_toks, err)) {
        return false;
    }
    if (prompt_toks.size() > 128) prompt_toks.resize(128);
    out.clear();
    out.reserve(head_toks.size() + prompt_toks.size() + tail_toks.size());
    out.insert(out.end(), head_toks.begin(), head_toks.end());
    out.insert(out.end(), prompt_toks.begin(), prompt_toks.end());
    out.insert(out.end(), tail_toks.begin(), tail_toks.end());
    return true;
}

// ---------------------------------------------------------------------------
// text to image
// ---------------------------------------------------------------------------

static bool jev_bridge_apply(jev_engine * e, ggml_tensor * W, ggml_tensor * bias,
                             const float * in, int in_dim, int out_dim, int n,
                             float * out, std::string & err) {
    jev_scratch g;
    if (!jev_graph_begin(g, e->backend)) {
        err = "bridge graph init failed";
        return false;
    }
    ggml_tensor * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, in_dim, n);
    ggml_set_input(x);
    ggml_tensor * y = ggml_mul_mat(g.ctx, W, x);
    if (bias) y = ggml_add(g.ctx, y, bias);
    ggml_build_forward_expand(g.gf, y);
    if (!jev_graph_alloc(g)) {
        jev_graph_end(g);
        err = "bridge graph alloc failed";
        return false;
    }
    ggml_backend_tensor_set(x, in, 0, (size_t) in_dim * n * sizeof(float));
    if (!jev_graph_run(g)) {
        jev_graph_end(g);
        err = "bridge graph compute failed";
        return false;
    }
    ggml_backend_tensor_get(y, out, 0, (size_t) out_dim * n * sizeof(float));
    jev_graph_end(g);
    return true;
}

static void jev_engine_kv_clear(jev_engine * e) {
    if (!e || !e->ctx) return;
    llama_memory_clear(llama_get_memory(e->ctx), true);
    e->kv_cells = 0;
}

void jev_engine_clear_kv(jev_engine * e) {
    jev_engine_kv_clear(e);
}

int jev_engine_kv_tokens(const jev_engine * e) {
    return e ? e->kv_cells : 0;
}

// Choose the first position for this request. A kept request appends after the tokens already
// in the KV cache so later generation attends to them; it starts fresh when they do not fit.
static int jev_engine_kv_begin(jev_engine * e, bool keep_tokens, int add_cells, int add_pos, std::string & err) {
    int base = 0;
    if (keep_tokens) {
        const llama_pos last = llama_memory_seq_pos_max(llama_get_memory(e->ctx), 0);
        if (last >= 0) base = (int) last + 1;
    }
    if (!keep_tokens || e->kv_cells + add_cells > e->n_ctx || base + add_pos > e->n_ctx) {
        jev_engine_kv_clear(e);
        base = 0;
    }
    if (add_cells > e->n_ctx || add_pos > e->n_ctx) {
        err = "request too long for backbone context";
        return -1;
    }
    return base;
}

bool jev_engine_t2i(jev_engine * e, const char * prompt, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, bool keep_tokens, std::string & err) {
    if (!e || !prompt || !out_rgb) {
        err = "null t2i request";
        return false;
    }
    const int N = e->n_codes;
    const int H = e->hidden;
    const int D = e->backbone_width > 0 ? e->backbone_width : H;
    const int C = e->code_dim;
    const int K = e->codebook_size;

    std::vector<llama_token> ptoks;
    if (!jev_build_prompt_tokens(e, prompt, ptoks, err)) return false;
    if (ptoks.empty()) {
        err = "empty prompt after tokenization";
        return false;
    }
    if ((int) ptoks.size() + N + 8 > e->n_ctx) {
        err = "prompt too long for backbone context (" + std::to_string(ptoks.size()) + " tokens)";
        return false;
    }

    // 1. prompt through the backbone (causal)
    const int add_cells = (int) ptoks.size() + N;
    const int base = jev_engine_kv_begin(e, keep_tokens, add_cells, add_cells, err);
    if (base < 0) return false;
    llama_batch_ext_clear(e->batch);
    llama_set_causal_attn(e->ctx, true);
    for (size_t i = 0; i < ptoks.size(); ++i) {
        int32_t idx = llama_batch_ext_add_token(e->batch, 0, ptoks[i]);
        if (idx < 0) {
            err = "prompt batch add failed";
            return false;
        }
        llama_pos pos = (llama_pos) (base + (int) i);
        if (!llama_batch_ext_set_pos(e->batch, idx, &pos)) {
            err = "prompt batch pos failed";
            return false;
        }
    }
    int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    if (rc != 0) {
        err = "backbone prompt decode failed (" + std::to_string(rc) + ")";
        return false;
    }
    // 2. random state + tail embeddings through the ggml head
    std::vector<float> state((size_t) N * C);
    float t = 0.0f;
    if (!jev_engine_sample_state(e, seed, state.data(), t, err)) return false;
    if (const char * sp = std::getenv("JEV_STATE_RAW")) {
        FILE * sf = std::fopen(sp, "rb");
        if (sf) {
            if (std::fread(state.data(), sizeof(float), state.size(), sf) != state.size()) err = "state read failed";
            std::fclose(sf);
        }
        if (const char * tp = std::getenv("JEV_T")) t = std::strtof(tp, nullptr);
    }
    std::vector<float> tail((size_t) N * H);
    if (!jev_engine_tail_embed(e, state.data(), t, tail.data(), err)) return false;

    std::vector<float> tail_in_buf;
    const float * tail_in = tail.data();
    if (e->bridge_loaded || D != H) {
        tail_in_buf.resize((size_t) N * D);
        if (e->bridge_loaded) {
            if (!jev_bridge_apply(e, e->bw("bridge.tail.weight"), e->bw("bridge.tail.bias"),
                                  tail.data(), H, D, N, tail_in_buf.data(), err)) {
                return false;
            }
        } else {
            for (int i = 0; i < N; ++i) {
                float * dst = tail_in_buf.data() + (size_t) i * D;
                std::fill(dst, dst + D, 0.0f);
                const int cpy = std::min(H, D);
                std::memcpy(dst, tail.data() + (size_t) i * H, (size_t) cpy * sizeof(float));
            }
        }
        tail_in = tail_in_buf.data();
    }

    // 3. tail through the backbone: bidirectional among the tail tokens (non-causal
    //    attention over the KV that already holds the causal prompt)
    llama_batch_ext_clear(e->batch);
    llama_set_causal_attn(e->ctx, false);
    for (int i = 0; i < N; ++i) {
        llama_embd embd;
        embd.data = tail_in + (size_t) i * D;
        embd.n_rows = 1;
        embd.n_embd = (size_t) D;
        int32_t idx = llama_batch_ext_add_embd(e->batch, 0, embd);
        if (idx < 0) {
            llama_set_causal_attn(e->ctx, true);
            err = "tail batch add embd failed (" + std::to_string(idx) + ")";
            return false;
        }
        const llama_pos p = (llama_pos) (base + (int) ptoks.size() + i);
        llama_pos pos4[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(e->batch, idx, pos4) ||
            !llama_batch_ext_set_output_embd(e->batch, idx, true)) {
            llama_set_causal_attn(e->ctx, true);
            err = "tail batch set pos/output failed";
            return false;
        }
    }
    rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    llama_set_causal_attn(e->ctx, true);
    if (rc != 0) {
        err = "backbone tail decode failed (" + std::to_string(rc) + ")";
        return false;
    }
    std::vector<float> hq((size_t) N * H);
    if (!e->bridge_loaded && D == H) {
        for (int i = 0; i < N; ++i) {
            const float * row = llama_get_embeddings_ith(e->ctx, i);
            if (!row) {
                err = "backbone embedding " + std::to_string(i) + " missing";
                return false;
            }
            std::memcpy(hq.data() + (size_t) i * H, row, (size_t) H * sizeof(float));
        }
    } else {
        std::vector<float> hq_raw((size_t) N * D);
        for (int i = 0; i < N; ++i) {
            const float * row = llama_get_embeddings_ith(e->ctx, i);
            if (!row) {
                err = "backbone embedding " + std::to_string(i) + " missing";
                return false;
            }
            std::memcpy(hq_raw.data() + (size_t) i * D, row, (size_t) D * sizeof(float));
        }
        if (e->bridge_loaded) {
            if (!jev_bridge_apply(e, e->bw("bridge.out.weight"), e->bw("bridge.out.bias"),
                                  hq_raw.data(), D, H, N, hq.data(), err)) {
                return false;
            }
        } else {
            const int cpy = std::min(H, D);
            for (int i = 0; i < N; ++i) {
                float * dst = hq.data() + (size_t) i * H;
                std::fill(dst, dst + H, 0.0f);
                std::memcpy(dst, hq_raw.data() + (size_t) i * D, (size_t) cpy * sizeof(float));
            }
        }
    }

    if (keep_tokens) e->kv_cells += add_cells;
    else jev_engine_kv_clear(e);

    // 4. image head + code sampling
    std::vector<float> logits((size_t) N * K);
    if (!jev_engine_head_logits(e, hq.data(), state.data(), t, logits.data(), err)) return false;
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t) (seed ^ 0x9e3779b97f4a7c15ULL)));
    std::vector<int32_t> codes(N);
    std::vector<llama_token_data> cur(K);
    for (int i = 0; i < N; ++i) {
        const float * row = logits.data() + (size_t) i * K;
        for (int k = 0; k < K; ++k) {
            cur[k].id = k;
            cur[k].logit = row[k];
            cur[k].p = 0.0f;
        }
        llama_token_data_array arr{cur.data(), cur.size(), -1, false};
        llama_sampler_apply(smpl, &arr);
        codes[i] = (int32_t) arr.data[arr.selected].id;
    }
    llama_sampler_free(smpl);
    if (out_codes) std::memcpy(out_codes, codes.data(), (size_t) N * sizeof(int32_t));

    // 5. TA-TiTok decoder with CLIP text guidance
    if (!jev_codec_decode(e->codec, codes.data(), prompt, out_rgb, err)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// vision prefix: image + instruction through the loaded mtmd projector
// ---------------------------------------------------------------------------

struct jev_img_forward_info {
    int img_start = 0; // first position of the image in the prefix (len of head tokens)
    int next_pos = 0;  // first position after the whole prefix
    int gh = 0;
    int gw = 0;
};

static bool jev_engine_read_outputs(jev_engine * e, int n, int dim, std::vector<float> & out, std::string & err) {
    out.resize((size_t) n * dim);
    for (int i = 0; i < n; ++i) {
        const float * row = llama_get_embeddings_ith(e->ctx, i);
        if (!row) {
            err = "backbone embedding " + std::to_string(i) + " missing";
            return false;
        }
        std::memcpy(out.data() + (size_t) i * dim, row, (size_t) dim * sizeof(float));
    }
    return true;
}

// map backbone-width rows to the head width using the bridge out map, or pad/truncate
static bool jev_engine_to_head(jev_engine * e, const std::vector<float> & in, int n,
                               std::vector<float> & out, std::string & err) {
    const int D = e->backbone_width > 0 ? e->backbone_width : e->hidden;
    const int H = e->hidden;
    if (!e->bridge_loaded && D == H) {
        out = in;
        return true;
    }
    if (e->bridge_loaded) {
        out.resize((size_t) n * H);
        return jev_bridge_apply(e, e->bw("bridge.out.weight"), e->bw("bridge.out.bias"),
                                in.data(), D, H, n, out.data(), err);
    }
    out.assign((size_t) n * H, 0.0f);
    const int cpy = std::min(H, D);
    for (int i = 0; i < n; ++i) {
        std::memcpy(out.data() + (size_t) i * H, in.data() + (size_t) i * D, (size_t) cpy * sizeof(float));
    }
    return true;
}

static bool jev_engine_add_text_tokens(jev_engine * e, const std::vector<llama_token> & toks,
                                       int & cursor, std::string & err) {
    for (llama_token tk : toks) {
        int32_t idx = llama_batch_ext_add_token(e->batch, 0, tk);
        if (idx < 0) {
            err = "prefix batch add token failed";
            return false;
        }
        llama_pos pos = (llama_pos) cursor++;
        if (!llama_batch_ext_set_pos(e->batch, idx, &pos)) {
            err = "prefix batch pos failed";
            return false;
        }
    }
    return true;
}

// Run the image + instruction prefix through the backbone with causal attention. The text tokens
// around the image come from the chat template + mtmd_tokenize (which adds the vision tokens at
// the media marker); the instruction is tokenized separately and cut to 128 tokens when asked.
static bool jev_engine_image_prefix_forward(jev_engine * e, const uint8_t * rgb, int iw, int ih,
                                            const std::string & instruction, bool cut_instruction,
                                            bool keep_tokens, int extra_cells, int extra_pos,
                                            jev_img_forward_info & info, std::vector<float> * out_vis,
                                            std::string & err) {
    if (!e->mctx) {
        err = "vision projector (mmproj) is not loaded; start llama-server with --mmproj";
        return false;
    }
    if (!rgb || iw <= 0 || ih <= 0) {
        err = "invalid image input";
        return false;
    }
    const int D = e->backbone_width > 0 ? e->backbone_width : llama_model_n_embd(e->model);
    const int D_inp = llama_model_n_embd_inp(e->model);
    if (D_inp != D) {
        err = "vision projector output width " + std::to_string(D_inp) +
              " does not match backbone width " + std::to_string(D);
        return false;
    }

    std::vector<llama_token> instr_toks;
    if (!jev_tokenize(e->model, instruction, true, instr_toks, err)) return false;
    if (cut_instruction && instr_toks.size() > 128) instr_toks.resize(128);

    const char * marker = mtmd_get_marker(e->mctx);
    common_chat_templates_ptr tmpls = common_chat_templates_init(e->model, "");
    common_chat_templates_inputs in;
    common_chat_msg msg;
    msg.role = "user";
    msg.content = marker;
    in.messages.push_back(msg);
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.enable_thinking = false;
    common_chat_params cp = common_chat_templates_apply(tmpls.get(), in);
    std::string formatted = cp.prompt.str();

    mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) iw, (uint32_t) ih, rgb);
    if (!bmp) {
        err = "cannot create image bitmap";
        return false;
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text txt{ formatted.c_str(), formatted.size(), false, true };
    const mtmd_bitmap * bmps[1] = { bmp };
    int32_t tok_rc = mtmd_tokenize(e->mctx, chunks, &txt, bmps, 1);
    mtmd_bitmap_free(bmp);
    if (tok_rc != 0) {
        mtmd_input_chunks_free(chunks);
        err = "vision tokenizer failed (code " + std::to_string(tok_rc) + ")";
        return false;
    }

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    const mtmd_input_chunk * c_head = n_chunks > 0 ? mtmd_input_chunks_get(chunks, 0) : nullptr;
    const mtmd_input_chunk * c_img  = n_chunks > 1 ? mtmd_input_chunks_get(chunks, 1) : nullptr;
    const mtmd_input_chunk * c_tail = n_chunks > 2 ? mtmd_input_chunks_get(chunks, 2) : nullptr;
    if (n_chunks != 3 || !c_head || !c_img || !c_tail ||
        mtmd_input_chunk_get_type(c_head) != MTMD_INPUT_CHUNK_TYPE_TEXT ||
        mtmd_input_chunk_get_type(c_img)  != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
        mtmd_input_chunk_get_type(c_tail) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        mtmd_input_chunks_free(chunks);
        err = "unexpected vision prompt layout from the chat template";
        return false;
    }
    size_t n_head = 0, n_tail_all = 0;
    const llama_token * head_toks = mtmd_input_chunk_get_tokens_text(c_head, &n_head);
    const llama_token * tail_all  = mtmd_input_chunk_get_tokens_text(c_tail, &n_tail_all);
    const mtmd_image_tokens * image = mtmd_input_chunk_get_tokens_image(c_img);
    const size_t n_img = mtmd_input_chunk_get_n_tokens(c_img);
    if (!image || n_head == 0 || n_img == 0 || n_tail_all == 0 || !head_toks || !tail_all) {
        mtmd_input_chunks_free(chunks);
        err = "empty vision prompt pieces";
        return false;
    }
    const bool mrope = mtmd_decode_use_mrope(e->mctx);
    if (mtmd_encode_chunk(e->mctx, c_img) != 0) {
        mtmd_input_chunks_free(chunks);
        err = "vision projector encode failed";
        return false;
    }
    const float * embd = mtmd_get_output_embd(e->mctx);
    if (!embd) {
        mtmd_input_chunks_free(chunks);
        err = "vision projector returned no embeddings";
        return false;
    }
    std::vector<float> vis((size_t) n_img * (size_t) D);
    std::memcpy(vis.data(), embd, vis.size() * sizeof(float));

    int gw = (int) n_img, gh = 1;
    std::vector<llama_pos> img_pos((size_t) n_img * 4, 0);
    for (size_t i = 0; i < n_img; ++i) {
        if (mrope) {
            mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, 0, i);
            img_pos[i * 4 + 0] = rel.t;
            img_pos[i * 4 + 1] = rel.y;
            img_pos[i * 4 + 2] = rel.x;
            img_pos[i * 4 + 3] = rel.z;
        } else {
            const llama_pos p = (llama_pos) i;
            img_pos[i * 4 + 0] = p;
            img_pos[i * 4 + 1] = p;
            img_pos[i * 4 + 2] = p;
            img_pos[i * 4 + 3] = p;
        }
    }
    if (mrope) {
        const llama_pos last_x = img_pos[(n_img - 1) * 4 + 2];
        const llama_pos last_y = img_pos[(n_img - 1) * 4 + 1];
        gw = (int) last_x + 1;
        gh = (int) last_y + 1;
        if ((size_t) gh * (size_t) gw != n_img || gw <= 0 || gh <= 0) {
            mtmd_input_chunks_free(chunks);
            err = "invalid vision token grid";
            return false;
        }
    }
    // the tail chunk starts with the end-of-vision token(s): the reference keeps the single
    // <|vision_end|> token before the instruction as its own "mid" piece
    const size_t n_mid = 1;
    std::vector<llama_token> head(head_toks, head_toks + n_head);
    std::vector<llama_token> mid(tail_all, tail_all + n_mid);
    std::vector<llama_token> tail(tail_all + n_mid, tail_all + n_tail_all);
    mtmd_input_chunks_free(chunks);

    const int prefix_cells = (int) (n_head + n_img + n_mid + instr_toks.size() + tail.size());
    const int prefix_pos = (int) (n_head + (mrope ? std::max(gh, gw) : (int) n_img) + n_mid +
                                  instr_toks.size() + tail.size());
    const int base = jev_engine_kv_begin(e, keep_tokens, prefix_cells + extra_cells, prefix_pos + extra_pos, err);
    if (base < 0) return false;
    llama_batch_ext_clear(e->batch);
    llama_set_causal_attn(e->ctx, true);
    int cursor = base;
    if (!jev_engine_add_text_tokens(e, head, cursor, err)) return false;
    const int img_start = cursor;
    for (size_t i = 0; i < n_img; ++i) {
        llama_embd em;
        em.data = vis.data() + i * (size_t) D;
        em.n_rows = 1;
        em.n_embd = (size_t) D;
        int32_t idx = llama_batch_ext_add_embd(e->batch, 0, em);
        if (idx < 0) {
            err = "vision batch add failed (" + std::to_string(idx) + ")";
            return false;
        }
        llama_pos pos4[4];
        if (mrope) {
            pos4[0] = img_start + img_pos[i * 4 + 0];
            pos4[1] = img_start + img_pos[i * 4 + 1];
            pos4[2] = img_start + img_pos[i * 4 + 2];
            pos4[3] = img_pos[i * 4 + 3];
        } else {
            const llama_pos p = (llama_pos) (img_start + (int) i);
            pos4[0] = pos4[1] = pos4[2] = pos4[3] = p;
        }
        if (!llama_batch_ext_set_pos(e->batch, idx, pos4)) {
            err = "vision batch pos failed";
            return false;
        }
    }
    cursor = img_start + (mrope ? std::max(gh, gw) : (int) n_img);
    if (!jev_engine_add_text_tokens(e, mid, cursor, err)) return false;
    if (!jev_engine_add_text_tokens(e, instr_toks, cursor, err)) return false;
    if (!jev_engine_add_text_tokens(e, tail, cursor, err)) return false;
    info.img_start = img_start;
    info.next_pos = cursor;
    info.gh = gh;
    info.gw = gw;
    int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    if (rc != 0) {
        err = "backbone image prefix decode failed (" + std::to_string(rc) + ")";
        return false;
    }
    e->kv_cells += prefix_cells;
    if (out_vis) *out_vis = std::move(vis);
    return true;
}

// map head-width rows to the backbone input width using the bridge tail map, or pad/truncate
static bool jev_engine_to_tail(jev_engine * e, const std::vector<float> & in, int n,
                               std::vector<float> & out, std::string & err) {
    const int H = e->hidden;
    const int D = e->backbone_width > 0 ? e->backbone_width : H;
    if (!e->bridge_loaded && D == H) {
        out = in;
        return true;
    }
    out.resize((size_t) n * D);
    if (e->bridge_loaded) {
        return jev_bridge_apply(e, e->bw("bridge.tail.weight"), e->bw("bridge.tail.bias"),
                                in.data(), H, D, n, out.data(), err);
    }
    const int cpy = std::min(H, D);
    for (int i = 0; i < n; ++i) {
        float * dst = out.data() + (size_t) i * D;
        std::fill(dst, dst + D, 0.0f);
        std::memcpy(dst, in.data() + (size_t) i * H, (size_t) cpy * sizeof(float));
    }
    return true;
}

// tail embeddings for image-to-image: random state -> z_in/z_pos/tc -> bridge to backbone width
static bool jev_engine_i2i_tail_input(jev_engine * e, uint64_t seed, std::vector<float> & state, float & t,
                                      std::vector<float> & tail_in_d, std::string & err) {
    const int N = e->n_codes;
    const int C = e->code_dim;
    const int H = e->hidden;
    state.resize((size_t) N * C);
    if (!jev_engine_sample_state(e, seed, state.data(), t, err)) return false;
    std::vector<float> tail((size_t) N * H);
    if (!jev_engine_tail_embed(e, state.data(), t, tail.data(), err)) return false;
    return jev_engine_to_tail(e, tail, N, tail_in_d, err);
}

// ---------------------------------------------------------------------------
// image to image (source decoder)
// ---------------------------------------------------------------------------

bool jev_engine_i2i(jev_engine * e, const char * instruction, const char * decoder_text, int decoder_task_id,
                    const uint8_t * src_rgb, uint64_t seed, uint8_t * out_rgb, int32_t * out_codes, bool keep_tokens, std::string & err) {
    if (!e || !instruction || !decoder_text || !src_rgb || !out_rgb) {
        err = "null i2i request";
        return false;
    }
    const int N = e->n_codes;
    const int H = e->hidden;
    const int D = e->backbone_width > 0 ? e->backbone_width : H;
    const int K = e->codebook_size;

    jev_img_forward_info info;
    if (!jev_engine_image_prefix_forward(e, src_rgb, 512, 512, instruction, true, keep_tokens,
                                         N, N + 8, info, nullptr, err)) {
        return false;
    }
    if (info.next_pos + N + 8 > e->n_ctx) {
        err = "image prefix too long for backbone context (" + std::to_string(info.next_pos) + " positions)";
        return false;
    }

    std::vector<float> state, tail_in;
    float t = 0.0f;
    if (!jev_engine_i2i_tail_input(e, seed, state, t, tail_in, err)) return false;

    llama_batch_ext_clear(e->batch);
    llama_set_causal_attn(e->ctx, false);
    for (int i = 0; i < N; ++i) {
        llama_embd embd;
        embd.data = tail_in.data() + (size_t) i * D;
        embd.n_rows = 1;
        embd.n_embd = (size_t) D;
        int32_t idx = llama_batch_ext_add_embd(e->batch, 0, embd);
        if (idx < 0) {
            llama_set_causal_attn(e->ctx, true);
            err = "i2i tail batch add embd failed (" + std::to_string(idx) + ")";
            return false;
        }
        const llama_pos p = (llama_pos) (info.next_pos + i);
        llama_pos pos4[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(e->batch, idx, pos4) ||
            !llama_batch_ext_set_output_embd(e->batch, idx, true)) {
            llama_set_causal_attn(e->ctx, true);
            err = "i2i tail batch set pos/output failed";
            return false;
        }
    }
    int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    llama_set_causal_attn(e->ctx, true);
    if (rc != 0) {
        err = "backbone i2i tail decode failed (" + std::to_string(rc) + ")";
        return false;
    }

    std::vector<float> hq_raw, hq;
    if (!jev_engine_read_outputs(e, N, D, hq_raw, err)) return false;
    if (keep_tokens) e->kv_cells += N;
    else jev_engine_kv_clear(e);
    if (!jev_engine_to_head(e, hq_raw, N, hq, err)) return false;

    std::vector<float> logits((size_t) N * K);
    if (!jev_engine_head_logits(e, hq.data(), state.data(), t, logits.data(), err)) return false;

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t) (seed ^ 0x9e3779b97f4a7c15ULL)));
    std::vector<int32_t> codes(N);
    std::vector<llama_token_data> cur(K);
    for (int i = 0; i < N; ++i) {
        const float * row = logits.data() + (size_t) i * K;
        for (int k = 0; k < K; ++k) {
            cur[k].id = k;
            cur[k].logit = row[k];
            cur[k].p = 0.0f;
        }
        llama_token_data_array arr{cur.data(), cur.size(), -1, false};
        llama_sampler_apply(smpl, &arr);
        codes[i] = (int32_t) arr.data[arr.selected].id;
    }
    llama_sampler_free(smpl);
    if (out_codes) std::memcpy(out_codes, codes.data(), (size_t) N * sizeof(int32_t));

    if (!jev_codec_decode_source(e->codec, codes.data(), decoder_text, decoder_task_id, src_rgb, out_rgb, err)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// dense prediction helpers
// ---------------------------------------------------------------------------

static void jev_bilinear_u8(const uint8_t * src, int sw, int sh, int dw, int dh, std::vector<uint8_t> & dst) {
    dst.resize((size_t) dw * dh * 3);
    const double sx_scale = (double) sw / (double) dw;
    const double sy_scale = (double) sh / (double) dh;
    for (int y = 0; y < dh; ++y) {
        double sy = (y + 0.5) * sy_scale - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double) (sh - 1)) sy = (double) (sh - 1);
        const int y0 = (int) std::floor(sy);
        const int y1 = std::min(y0 + 1, sh - 1);
        const double fy = sy - (double) y0;
        for (int x = 0; x < dw; ++x) {
            double sx = (x + 0.5) * sx_scale - 0.5;
            if (sx < 0.0) sx = 0.0;
            if (sx > (double) (sw - 1)) sx = (double) (sw - 1);
            const int x0 = (int) std::floor(sx);
            const int x1 = std::min(x0 + 1, sw - 1);
            const double fx = sx - (double) x0;
            for (int c = 0; c < 3; ++c) {
                const double v00 = src[((size_t) y0 * sw + x0) * 3 + c];
                const double v01 = src[((size_t) y0 * sw + x1) * 3 + c];
                const double v10 = src[((size_t) y1 * sw + x0) * 3 + c];
                const double v11 = src[((size_t) y1 * sw + x1) * 3 + c];
                const double v = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) +
                                 (v10 * (1.0 - fx) + v11 * fx) * fy;
                dst[((size_t) y * dw + x) * 3 + c] = (uint8_t) std::clamp<long>(std::lround(v), 0, 255);
            }
        }
    }
}

static void jev_bilinear_planes(const std::vector<float> & src, int c, int sh, int sw,
                                int dh, int dw, std::vector<float> & dst) {
    dst.resize((size_t) c * dh * dw);
    const double sx_scale = (double) sw / (double) dw;
    const double sy_scale = (double) sh / (double) dh;
    for (int ch = 0; ch < c; ++ch) {
        const float * sp = src.data() + (size_t) ch * sh * sw;
        float * dp = dst.data() + (size_t) ch * dh * dw;
        for (int y = 0; y < dh; ++y) {
            double sy = (y + 0.5) * sy_scale - 0.5;
            if (sy < 0.0) sy = 0.0;
            if (sy > (double) (sh - 1)) sy = (double) (sh - 1);
            const int y0 = (int) std::floor(sy);
            const int y1 = std::min(y0 + 1, sh - 1);
            const double fy = sy - (double) y0;
            for (int x = 0; x < dw; ++x) {
                double sx = (x + 0.5) * sx_scale - 0.5;
                if (sx < 0.0) sx = 0.0;
                if (sx > (double) (sw - 1)) sx = (double) (sw - 1);
                const int x0 = (int) std::floor(sx);
                const int x1 = std::min(x0 + 1, sw - 1);
                const double fx = sx - (double) x0;
                const double v00 = sp[(size_t) y0 * sw + x0];
                const double v01 = sp[(size_t) y0 * sw + x1];
                const double v10 = sp[(size_t) y1 * sw + x0];
                const double v11 = sp[(size_t) y1 * sw + x1];
                dp[(size_t) y * dw + x] = (float) ((v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) +
                                                   (v10 * (1.0 - fx) + v11 * fx) * fy);
            }
        }
    }
}

static float jev_percentile(const std::vector<float> & vals, double q) {
    if (vals.empty()) return 0.0f;
    std::vector<float> s = vals;
    std::sort(s.begin(), s.end());
    const double rank = (double) (s.size() - 1) * q / 100.0;
    const size_t lo = (size_t) std::floor(rank);
    const size_t hi = (size_t) std::ceil(rank);
    const double frac = rank - (double) lo;
    return (float) ((1.0 - frac) * (double) s[lo] + frac * (double) s[hi]);
}

bool jev_engine_dense(jev_engine * e, const char * task, const char * instruction,
                      const uint8_t * rgb, int w, int h, uint8_t * out_rgb, jev_dense_info & info, std::string & err) {
    if (!e || !task || !instruction || !rgb || w <= 0 || h <= 0 || !out_rgb) {
        err = "null dense request";
        return false;
    }
    int C = 0;
    if (strcmp(task, "seg") == 0) C = 13;
    else if (strcmp(task, "depth") == 0) C = 1;
    else if (strcmp(task, "normal") == 0) C = 3;
    else {
        err = std::string("unknown dense task: ") + task;
        return false;
    }
    const int NQ = 432, GH = 18, GW = 24, WIN = 16, SUB = 8;
    const int H = e->hidden;
    const int D = e->backbone_width > 0 ? e->backbone_width : H;
    const std::string pfx = std::string("head.dense_heads.") + task + ".";
    for (const char * t : { "head.dense_queries", "head.dense_q_vis.weight", "head.dense_q_vis.bias" }) {
        if (!e->w(t)) {
            err = std::string("missing dense tensor ") + t + "; rebuild jeveration-head.gguf with conversion/jeveration.py";
            return false;
        }
    }
    for (const std::string & t : { pfx + "0.weight", pfx + "0.bias", pfx + "2.weight", pfx + "2.bias" }) {
        if (!e->w(t)) {
            err = "missing dense tensor " + t + "; rebuild jeveration-head.gguf with conversion/jeveration.py";
            return false;
        }
    }

    // the vision tower reads the picture resized bilinearly to 576 x 768 (round, clamp)
    std::vector<uint8_t> vis_rgb;
    jev_bilinear_u8(rgb, w, h, 768, 576, vis_rgb);

    jev_img_forward_info fi;
    std::vector<float> vis;
    if (!jev_engine_image_prefix_forward(e, vis_rgb.data(), 768, 576, instruction, false, false,
                                         NQ, NQ + 8, fi, &vis, err)) {
        return false;
    }
    if (fi.gh != GH || fi.gw != GW || vis.size() != (size_t) NQ * D) {
        err = "dense prediction needs an 18 x 24 vision grid; got " + std::to_string(fi.gh) + " x " +
              std::to_string(fi.gw);
        return false;
    }
    if (fi.next_pos + NQ + 8 > e->n_ctx) {
        err = "dense prefix too long for backbone context (" + std::to_string(fi.next_pos) + " positions)";
        return false;
    }

    // spatial queries q = dense_queries + dense_q_vis(vis)
    std::vector<float> vis_h, q_vec((size_t) NQ * H);
    if (!jev_engine_to_head(e, vis, NQ, vis_h, err)) return false;
    {
        jev_scratch g;
        if (!jev_graph_begin(g, e->backend)) {
            err = "dense query graph init failed";
            return false;
        }
        ggml_context * ctx = g.ctx;
        ggml_tensor * v_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, NQ);
        ggml_set_input(v_in);
        ggml_tensor * q = jev_lin(ctx, v_in, e->w("head.dense_q_vis.weight"), e->w("head.dense_q_vis.bias"));
        q = ggml_add(ctx, q, e->w("head.dense_queries"));
        ggml_build_forward_expand(g.gf, q);
        if (!jev_graph_alloc(g)) {
            jev_graph_end(g);
            err = "dense query graph alloc failed";
            return false;
        }
        ggml_backend_tensor_set(v_in, vis_h.data(), 0, vis_h.size() * sizeof(float));
        if (!jev_graph_run(g)) {
            jev_graph_end(g);
            err = "dense query graph compute failed";
            return false;
        }
        ggml_backend_tensor_get(q, q_vec.data(), 0, q_vec.size() * sizeof(float));
        jev_graph_end(g);
    }

    // the spatial queries continue after the prefix (non-causal, M-RoPE cell positions); they
    // enter the backbone at its own input width, so map them through the bridge tail map
    std::vector<float> q_vec_d;
    if (!jev_engine_to_tail(e, q_vec, NQ, q_vec_d, err)) return false;
    const bool mrope = mtmd_decode_use_mrope(e->mctx);
    llama_batch_ext_clear(e->batch);
    llama_set_causal_attn(e->ctx, false);
    for (int i = 0; i < NQ; ++i) {
        llama_embd em;
        em.data = q_vec_d.data() + (size_t) i * D;
        em.n_rows = 1;
        em.n_embd = (size_t) D;
        int32_t idx = llama_batch_ext_add_embd(e->batch, 0, em);
        if (idx < 0) {
            llama_set_causal_attn(e->ctx, true);
            err = "dense query batch add failed (" + std::to_string(idx) + ")";
            return false;
        }
        llama_pos pos4[4];
        if (mrope) {
            const int row = i / GW;
            const int col = i % GW;
            pos4[0] = (llama_pos) fi.next_pos;
            pos4[1] = (llama_pos) (fi.img_start + row);
            pos4[2] = (llama_pos) (fi.img_start + col);
            pos4[3] = 0;
        } else {
            const llama_pos p = (llama_pos) (fi.next_pos + i);
            pos4[0] = pos4[1] = pos4[2] = pos4[3] = p;
        }
        if (!llama_batch_ext_set_pos(e->batch, idx, pos4) ||
            !llama_batch_ext_set_output_embd(e->batch, idx, true)) {
            llama_set_causal_attn(e->ctx, true);
            err = "dense query batch set pos/output failed";
            return false;
        }
    }
    int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    llama_set_causal_attn(e->ctx, true);
    if (rc != 0) {
        err = "backbone dense query decode failed (" + std::to_string(rc) + ")";
        return false;
    }
    std::vector<float> hq_d, hq;
    if (!jev_engine_read_outputs(e, NQ, D, hq_d, err)) return false;
    jev_engine_kv_clear(e);
    if (!jev_engine_to_head(e, hq_d, NQ, hq, err)) return false;

    // task MLP: hidden -> 1024 -> SiLU -> win*win*C
    const int out_dim = WIN * WIN * C;
    std::vector<float> o((size_t) NQ * out_dim);
    {
        jev_scratch g;
        if (!jev_graph_begin(g, e->backend)) {
            err = "dense head graph init failed";
            return false;
        }
        ggml_context * ctx = g.ctx;
        ggml_tensor * hq_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, NQ);
        ggml_set_input(hq_in);
        ggml_tensor * x = jev_lin(ctx, hq_in, e->w(pfx + "0.weight"), e->w(pfx + "0.bias"));
        x = ggml_silu(ctx, x);
        x = jev_lin(ctx, x, e->w(pfx + "2.weight"), e->w(pfx + "2.bias"));
        ggml_build_forward_expand(g.gf, x);
        if (!jev_graph_alloc(g)) {
            jev_graph_end(g);
            err = "dense head graph alloc failed";
            return false;
        }
        ggml_backend_tensor_set(hq_in, hq.data(), 0, hq.size() * sizeof(float));
        if (!jev_graph_run(g)) {
            jev_graph_end(g);
            err = "dense head graph compute failed";
            return false;
        }
        ggml_backend_tensor_get(x, o.data(), 0, o.size() * sizeof(float));
        jev_graph_end(g);
    }

    // tent-weighted overlap-add fold: 18 x 24 queries of 16 x 16 windows (stride 8) -> 144 x 192 maps
    const int raw_h = GH * SUB, raw_w = GW * SUB;
    float tent[WIN];
    for (int i = 0; i < WIN; ++i) tent[i] = 1.0f - std::fabs((float) i + 0.5f - (float) SUB) / (float) SUB;
    std::vector<float> num((size_t) C * raw_h * raw_w, 0.0f);
    std::vector<float> den((size_t) raw_h * raw_w, 0.0f);
    for (int q = 0; q < NQ; ++q) {
        const int qr = q / GW;
        const int qc = q % GW;
        const float * oq = o.data() + (size_t) q * out_dim;
        for (int wy = 0; wy < WIN; ++wy) {
            const int oh = qr * SUB - SUB / 2 + wy;
            if (oh < 0 || oh >= raw_h) continue;
            for (int wx = 0; wx < WIN; ++wx) {
                const int ow = qc * SUB - SUB / 2 + wx;
                if (ow < 0 || ow >= raw_w) continue;
                const float wgt = tent[wy] * tent[wx];
                const size_t pix = (size_t) oh * raw_w + ow;
                den[pix] += wgt;
                const float * src = oq + (size_t) (wy * WIN + wx) * C;
                for (int c = 0; c < C; ++c) {
                    num[((size_t) c * raw_h + oh) * raw_w + ow] += src[c] * wgt;
                }
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        float * plane = num.data() + (size_t) c * raw_h * raw_w;
        for (size_t pix = 0; pix < (size_t) raw_h * raw_w; ++pix) {
            plane[pix] = den[pix] > 0.0f ? plane[pix] / den[pix] : 0.0f;
        }
    }

    std::vector<float> raw;
    jev_bilinear_planes(num, C, raw_h, raw_w, h, w, raw);
    const size_t npix = (size_t) w * h;

    if (C == 13) {
        static const uint8_t palette[13][3] = {
            {230, 159, 0}, {204, 121, 167}, {240, 228, 186}, {213, 94, 0}, {166, 118, 82},
            {86, 180, 233}, {0, 158, 115}, {240, 200, 60}, {180, 70, 110}, {120, 90, 200},
            {40, 40, 40}, {200, 205, 215}, {110, 200, 230},
        };
        info.seg_class_mask = 0;
        for (size_t pix = 0; pix < npix; ++pix) {
            int best = 0;
            float bv = raw[pix];
            for (int c = 1; c < C; ++c) {
                const float v = raw[(size_t) c * npix + pix];
                if (v > bv) { bv = v; best = c; }
            }
            info.seg_class_mask |= (1u << best);
            for (int c = 0; c < 3; ++c) {
                const float v = 0.85f * (float) palette[best][c] + 0.15f * (float) rgb[pix * 3 + c];
                out_rgb[pix * 3 + c] = (uint8_t) v;
            }
        }
    } else if (C == 1) {
        static const float ramp[5][3] = {
            {252.0f, 253.0f, 191.0f}, {252.0f, 137.0f, 97.0f}, {183.0f, 55.0f, 121.0f},
            {81.0f, 18.0f, 124.0f}, {0.0f, 0.0f, 4.0f},
        };
        std::vector<float> depth(npix);
        float dmin = 1e30f, dmax = -1e30f;
        for (size_t pix = 0; pix < npix; ++pix) {
            const float z = std::clamp(raw[pix], -5.0f, 5.0f);
            const float d = std::exp(z);
            depth[pix] = d;
            if (d < dmin) dmin = d;
            if (d > dmax) dmax = d;
        }
        info.depth_min = dmin;
        info.depth_max = dmax;
        const float lo = jev_percentile(depth, 2.0);
        const float hi = jev_percentile(depth, 98.0);
        const float span = std::max(hi - lo, 1e-3f);
        for (size_t pix = 0; pix < npix; ++pix) {
            const float v = std::clamp((depth[pix] - lo) / span, 0.0f, 1.0f) * 4.0f;
            int idx = (int) v;
            if (idx > 3) idx = 3;
            if (idx < 0) idx = 0;
            const float f = v - (float) idx;
            for (int c = 0; c < 3; ++c) {
                const float val = ramp[idx][c] * (1.0f - f) + ramp[idx + 1][c] * f;
                out_rgb[pix * 3 + c] = (uint8_t) val;
            }
        }
    } else {
        for (size_t pix = 0; pix < npix; ++pix) {
            float n[3] = { raw[pix], raw[npix + pix], raw[2 * npix + pix] };
            float norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (norm < 1e-12f) norm = 1e-12f;
            for (int c = 0; c < 3; ++c) {
                const float v = std::clamp(n[c] / norm, -1.0f, 1.0f);
                out_rgb[pix * 3 + c] = (uint8_t) ((v + 1.0f) * 127.5f);
            }
        }
    }
    return true;
}
