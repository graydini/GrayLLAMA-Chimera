#include "openmagvit2.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static std::string omv2_lower(std::string s) {
    for (auto & ch : s) ch = (char) std::tolower((unsigned char) ch);
    return s;
}

static bool omv2_reg_is_cuda(ggml_backend_dev_t dev) {
    if (!dev) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (!name) return false;
    return omv2_lower(name).find("cuda") != std::string::npos;
}

static ggml_backend_t omv2_make_backend(int n_gpu_layers) {
    ggml_backend_dev_t dev = nullptr;
    if (n_gpu_layers > 0) {
        for (int pass = 0; pass < 2 && !dev; ++pass) {
            if (pass == 1) ggml_backend_load_all();
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                auto t = ggml_backend_dev_type(d);
                if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && omv2_reg_is_cuda(d)) {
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

static int omv2_kv_u32(const gguf_context * g, const char * key, int def) {
    int id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return (int) gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return (int) gguf_get_val_i32(g, id);
        default: return def;
    }
}

static std::string omv2_kv_str(const gguf_context * g, const char * key, const char * def) {
    int id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) return def;
    const char * s = gguf_get_val_str(g, id);
    return s ? s : def;
}

struct omv2_ada_w {
    int c = 0;
    std::vector<float> gw, gb, bw, bb; // gamma [c,18], gamma bias [c], beta [c,18], beta bias [c]
};

struct omv2 {
    ggml_backend_t backend = nullptr;
    gguf_context * gguf = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::unordered_map<std::string, ggml_tensor *> w;

    int image_size = 512;
    int grid = 32;
    int z_channels = 18;
    int tokens = 1024;
    int codebook_dim = 18;
    int codebook_size = 1 << 18;
    int ch = 128;
    int num_res_blocks = 4;
    int groups = 32;
    int mult[5] = {1, 1, 2, 2, 4};

    omv2_ada_w ada[5];
};

static ggml_tensor * ow(omv2 * m, const std::string & name) {
    auto it = m->w.find(name);
    return it == m->w.end() ? nullptr : it->second;
}

static bool omv2_fetch_host(omv2 * m, const std::string & name, std::vector<float> & out, std::string & err) {
    ggml_tensor * t = ow(m, name);
    if (!t) {
        err = "missing tensor " + name;
        return false;
    }
    if (t->type != GGML_TYPE_F32) {
        err = "tensor " + name + " is not F32";
        return false;
    }
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    return true;
}

static bool omv2_load_weights(omv2 * m, const std::string & path, std::string & err) {
    ggml_context * wctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ &wctx };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        err = "cannot load GGUF " + path;
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, m->backend);
    if (!buf) {
        gguf_free(gctx);
        ggml_free(wctx);
        err = "cannot allocate weight buffer for " + path;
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
            err = std::string("missing tensor in context: ") + name;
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
        if (err.empty()) err = "failed reading tensor data from " + path;
        return false;
    }
    m->gguf = gctx;
    m->wctx = wctx;
    m->wbuf = buf;
    m->w.clear();
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
        m->w[t->name] = t;
    }
    return true;
}

// ---------------------------------------------------------------------------
// ggml graph helpers
// ---------------------------------------------------------------------------

struct omv2_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_backend_t backend = nullptr;
};

static bool omv2_graph_begin(omv2_graph & g, ggml_backend_t backend) {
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

static bool omv2_graph_alloc(omv2_graph & g) {
    g.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g.backend));
    if (!g.allocr) return false;
    return ggml_gallocr_alloc_graph(g.allocr, g.gf);
}

static bool omv2_graph_run(omv2_graph & g) {
    return ggml_backend_graph_compute(g.backend, g.gf) == GGML_STATUS_SUCCESS;
}

static void omv2_graph_end(omv2_graph & g) {
    if (g.allocr) ggml_gallocr_free(g.allocr);
    if (g.ctx) ggml_free(g.ctx);
    g.allocr = nullptr;
    g.ctx = nullptr;
}

static ggml_tensor * oconv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, ggml_tensor * bias, int stride, int pad) {
    ggml_tensor * y = ggml_conv_2d(ctx, kernel, x, stride, stride, pad, pad, 1, 1);
    if (bias) {
        y = ggml_add(ctx, y, ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1));
    }
    return y;
}

static ggml_tensor * ogn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias, int groups, float eps) {
    ggml_tensor * y = ggml_group_norm(ctx, x, groups, eps);
    if (weight) y = ggml_mul(ctx, y, ggml_reshape_4d(ctx, weight, 1, 1, weight->ne[0], 1));
    if (bias)   y = ggml_add(ctx, y, ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1));
    return y;
}

static ggml_tensor * ores_block(omv2 * m, ggml_context * ctx, const std::string & p, ggml_tensor * x,
                                int in_filters, int out_filters) {
    ggml_tensor * residual = x;
    if (in_filters != out_filters) {
        residual = oconv2d(ctx, x, ow(m, p + "nin_shortcut.weight"), nullptr, 1, 0);
    }
    ggml_tensor * h = ogn(ctx, x, ow(m, p + "norm1.weight"), ow(m, p + "norm1.bias"), 32, 1e-6f);
    h = ggml_silu(ctx, h);
    h = oconv2d(ctx, h, ow(m, p + "conv1.weight"), nullptr, 1, 1);
    h = ogn(ctx, h, ow(m, p + "norm2.weight"), ow(m, p + "norm2.bias"), 32, 1e-6f);
    h = ggml_silu(ctx, h);
    h = oconv2d(ctx, h, ow(m, p + "conv2.weight"), nullptr, 1, 1);
    return ggml_add(ctx, h, residual);
}

// depth_to_space(block_size=2), DCR mode:
// input  [W, H, 4*D, 1], channel c = (b1*2 + b2)*D + d
// output [2W, 2H, D], out[2w+b2, 2h+b1, d] = in[w, h, c]
static ggml_tensor * odepth_to_space_2(ggml_context * ctx, ggml_tensor * x) {
    const int64_t W = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t C = x->ne[2];
    GGML_ASSERT(C % 4 == 0);
    const int64_t D = C / 4;
    auto branch = [&](int b2) -> ggml_tensor * {
        ggml_tensor * ab = ggml_view_4d(ctx, x, W, H, D, 2,
                                        x->nb[1], x->nb[2], (size_t) 2 * D * x->nb[2],
                                        (size_t) b2 * D * x->nb[2]);
        ggml_tensor * p = ggml_permute(ctx, ab, 0, 2, 3, 1); // [W, 2, H, D] = (w, b1, h, d)
        ggml_tensor * c = ggml_cont(ctx, p);
        return ggml_reshape_3d(ctx, c, W, 2 * H, D);         // height interleave: y = 2*h + b1
    };
    ggml_tensor * y0 = branch(0);
    ggml_tensor * y1 = branch(1);
    // [1, W, 2H, D] then concat on dim 0 -> [2, W, 2H, D] = (b2, w, y, d)
    ggml_tensor * a0 = ggml_reshape_4d(ctx, y0, 1, W, 2 * H, D);
    ggml_tensor * a1 = ggml_reshape_4d(ctx, y1, 1, W, 2 * H, D);
    ggml_tensor * z = ggml_concat(ctx, a0, a1, 0);
    return ggml_reshape_3d(ctx, z, 2 * W, 2 * H, D);         // width interleave
}

static ggml_tensor * build_encoder(omv2 * m, ggml_context * ctx, ggml_tensor * input) {
    ggml_tensor * x = oconv2d(ctx, input, ow(m, "enc.conv_in.weight"), nullptr, 1, 1);
    int block_in = m->ch;
    for (int i = 0; i < 5; ++i) {
        const int block_out = m->ch * m->mult[i];
        for (int b = 0; b < m->num_res_blocks; ++b) {
            const std::string p = "enc.down." + std::to_string(i) + ".block." + std::to_string(b) + ".";
            x = ores_block(m, ctx, p, x, block_in, block_out);
            block_in = block_out;
        }
        if (i < 4) {
            const std::string p = "enc.down." + std::to_string(i) + ".downsample.";
            x = oconv2d(ctx, x, ow(m, p + "weight"), ow(m, p + "bias"), 2, 1);
        }
    }
    for (int b = 0; b < m->num_res_blocks; ++b) {
        const std::string p = "enc.mid_block." + std::to_string(b) + ".";
        x = ores_block(m, ctx, p, x, block_in, block_in);
    }
    x = ogn(ctx, x, ow(m, "enc.norm_out.weight"), ow(m, "enc.norm_out.bias"), 32, 1e-6f);
    x = ggml_silu(ctx, x);
    return oconv2d(ctx, x, ow(m, "enc.conv_out.weight"), ow(m, "enc.conv_out.bias"), 1, 0);
}

static ggml_tensor * build_decoder(omv2 * m, ggml_context * ctx, ggml_tensor * latent,
                                   ggml_tensor * scale_in[5], ggml_tensor * bias_in[5]) {
    ggml_tensor * x = oconv2d(ctx, latent, ow(m, "dec.conv_in.weight"), ow(m, "dec.conv_in.bias"), 1, 1);
    int block_in = m->ch * m->mult[4];
    for (int b = 0; b < m->num_res_blocks; ++b) {
        const std::string p = "dec.mid_block." + std::to_string(b) + ".";
        x = ores_block(m, ctx, p, x, block_in, block_in);
    }
    for (int i = 4; i >= 0; --i) {
        // AdaptiveGroupNorm over the quantized latent style.
        x = ggml_group_norm(ctx, x, 32, 1e-6f);
        x = ggml_mul(ctx, x, scale_in[i]);
        x = ggml_add(ctx, x, bias_in[i]);
        const int block_out = m->ch * m->mult[i];
        for (int b = 0; b < m->num_res_blocks; ++b) {
            const std::string p = "dec.up." + std::to_string(i) + ".block." + std::to_string(b) + ".";
            x = ores_block(m, ctx, p, x, block_in, block_out);
            block_in = block_out;
        }
        if (i > 0) {
            const std::string p = "dec.up." + std::to_string(i) + ".upsample.conv1.";
            x = oconv2d(ctx, x, ow(m, p + "weight"), ow(m, p + "bias"), 1, 1);
            x = odepth_to_space_2(ctx, x);
        }
    }
    x = ogn(ctx, x, ow(m, "dec.norm_out.weight"), ow(m, "dec.norm_out.bias"), 32, 1e-6f);
    x = ggml_silu(ctx, x);
    return oconv2d(ctx, x, ow(m, "dec.conv_out.weight"), ow(m, "dec.conv_out.bias"), 1, 1);
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

omv2 * omv2_load(const omv2_params & p, std::string & err) {
    err.clear();
    omv2 * m = new omv2();
    m->backend = omv2_make_backend(p.n_gpu_layers);
    if (!m->backend) {
        err = "no ggml backend available";
        delete m;
        return nullptr;
    }
    if (!omv2_load_weights(m, p.gguf, err)) {
        omv2_free(m);
        return nullptr;
    }
    const std::string kind = omv2_kv_str(m->gguf, "jeveration_codec.kind", "openmagvit2");
    if (kind != "openmagvit2") {
        err = "GGUF is not an Open-MAGVIT2 codec (kind=" + kind + ")";
        omv2_free(m);
        return nullptr;
    }
    m->image_size      = omv2_kv_u32(m->gguf, "jeveration_codec.image_size", 512);
    m->grid            = omv2_kv_u32(m->gguf, "jeveration_codec.grid_size", m->image_size / 16);
    m->z_channels      = omv2_kv_u32(m->gguf, "jeveration_codec.z_channels", 18);
    m->ch              = omv2_kv_u32(m->gguf, "jeveration_codec.channels", 128);
    m->num_res_blocks  = omv2_kv_u32(m->gguf, "jeveration_codec.num_res_blocks", 4);
    m->codebook_dim    = omv2_kv_u32(m->gguf, "jeveration_codec.codebook_dim", 18);
    m->codebook_size   = omv2_kv_u32(m->gguf, "jeveration_codec.codebook_size", 1 << 18);
    m->tokens          = omv2_kv_u32(m->gguf, "jeveration_codec.tokens", m->grid * m->grid);
    if (m->image_size != 512 || m->grid != 32 || m->z_channels != 18 || m->ch != 128 ||
        m->num_res_blocks != 4 || m->codebook_dim != 18) {
        err = "unsupported Open-MAGVIT2 config (expected 512 px, 16x, 18 channels, ch 128, 4 res blocks)";
        omv2_free(m);
        return nullptr;
    }
    if (omv2_kv_str(m->gguf, "jeveration_codec.ch_mult", "1,1,2,2,4") != "1,1,2,2,4") {
        err = "unsupported Open-MAGVIT2 ch_mult";
        omv2_free(m);
        return nullptr;
    }

    bool ok = true;
    auto need = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = ow(m, name);
        if (!t) {
            err = "missing tensor " + name;
            ok = false;
        }
        return t;
    };
    need("enc.conv_in.weight");
    need("enc.norm_out.weight"); need("enc.norm_out.bias");
    need("enc.conv_out.weight"); need("enc.conv_out.bias");
    for (int i = 0; i < 5; ++i) {
        for (int b = 0; b < m->num_res_blocks; ++b) {
            const std::string p = "enc.down." + std::to_string(i) + ".block." + std::to_string(b) + ".";
            for (const char * s : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "conv1.weight", "conv2.weight"}) {
                need(p + s);
            }
            if (i == 2 && b == 0) need(p + "nin_shortcut.weight");
            if (i == 4 && b == 0) need(p + "nin_shortcut.weight");
        }
        if (i < 4) {
            need("enc.down." + std::to_string(i) + ".downsample.weight");
            need("enc.down." + std::to_string(i) + ".downsample.bias");
        }
    }
    for (int b = 0; b < m->num_res_blocks; ++b) {
        const std::string p = "enc.mid_block." + std::to_string(b) + ".";
        for (const char * s : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "conv1.weight", "conv2.weight"}) {
            need(p + s);
        }
    }

    need("dec.conv_in.weight"); need("dec.conv_in.bias");
    need("dec.norm_out.weight"); need("dec.norm_out.bias");
    need("dec.conv_out.weight"); need("dec.conv_out.bias");
    for (int b = 0; b < m->num_res_blocks; ++b) {
        const std::string p = "dec.mid_block." + std::to_string(b) + ".";
        for (const char * s : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "conv1.weight", "conv2.weight"}) {
            need(p + s);
        }
    }
    const int dec_block_in[5] = {128, 256, 256, 512, 512};
    const int dec_block_out[5] = {128, 128, 256, 256, 512};
    for (int i = 0; i < 5; ++i) {
        const std::string ap = "dec.adaptive." + std::to_string(i) + ".";
        for (const char * s : {"gamma.weight", "gamma.bias", "beta.weight", "beta.bias"}) {
            need(ap + s);
        }
        for (int b = 0; b < m->num_res_blocks; ++b) {
            const std::string p = "dec.up." + std::to_string(i) + ".block." + std::to_string(b) + ".";
            for (const char * s : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "conv1.weight", "conv2.weight"}) {
                need(p + s);
            }
            if (dec_block_in[i] != dec_block_out[i] && b == 0) {
                need(p + "nin_shortcut.weight");
            }
        }
        if (i > 0) {
            need("dec.up." + std::to_string(i) + ".upsample.conv1.weight");
            need("dec.up." + std::to_string(i) + ".upsample.conv1.bias");
        }
    }
    if (!ok) {
        omv2_free(m);
        return nullptr;
    }

    for (int i = 0; i < 5; ++i) {
        const std::string ap = "dec.adaptive." + std::to_string(i) + ".";
        omv2_ada_w & a = m->ada[i];
        if (!omv2_fetch_host(m, ap + "gamma.weight", a.gw, err) ||
            !omv2_fetch_host(m, ap + "gamma.bias",   a.gb, err) ||
            !omv2_fetch_host(m, ap + "beta.weight",  a.bw, err) ||
            !omv2_fetch_host(m, ap + "beta.bias",    a.bb, err)) {
            omv2_free(m);
            return nullptr;
        }
        a.c = (int) a.gb.size();
        if (a.c != dec_block_in[i] || (int) a.bb.size() != a.c ||
            (int) a.gw.size() != a.c * m->codebook_dim || (int) a.bw.size() != a.c * m->codebook_dim) {
            err = "adaptive group norm weight shape mismatch at level " + std::to_string(i);
            omv2_free(m);
            return nullptr;
        }
    }
    return m;
}

void omv2_free(omv2 * m) {
    if (!m) return;
    if (m->wbuf) ggml_backend_buffer_free(m->wbuf);
    if (m->gguf) gguf_free(m->gguf);
    if (m->wctx) ggml_free(m->wctx);
    if (m->backend) ggml_backend_free(m->backend);
    delete m;
}

int omv2_image_size(const omv2 * m) { return m ? m->image_size : 0; }
int omv2_tokens(const omv2 * m) { return m ? m->tokens : 0; }

bool omv2_encode(omv2 * m, const uint8_t * rgb, int32_t * codes, std::string & err) {
    if (!m || !rgb || !codes) {
        err = "null encode request";
        return false;
    }
    const int S = m->image_size;
    const int G = m->grid;
    const int Z = m->z_channels;

    omv2_graph g;
    if (!omv2_graph_begin(g, m->backend)) {
        err = "encoder graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;
    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, 3, 1);
    ggml_set_input(input);
    ggml_tensor * out = build_encoder(m, ctx, input);
    ggml_build_forward_expand(g.gf, out);
    if (!omv2_graph_alloc(g)) {
        omv2_graph_end(g);
        err = "encoder graph alloc failed";
        return false;
    }
    if (std::getenv("OMV2_PRINT_ALLOC")) {
        std::fprintf(stderr, "omv2 encode S=%d graph alloc = %.1f MiB\n", S,
                     (double) ggml_gallocr_get_buffer_size(g.allocr, 0) / 1048576.0);
        omv2_graph_end(g);
        err = "alloc only";
        return false;
    }
    std::vector<float> in((size_t) 3 * S * S);
    for (int i = 0; i < S * S; ++i) {
        for (int c = 0; c < 3; ++c) {
            in[(size_t) c * S * S + i] = (float) rgb[(size_t) i * 3 + c] / 127.5f - 1.0f;
        }
    }
    ggml_backend_tensor_set(input, in.data(), 0, in.size() * sizeof(float));
    if (!omv2_graph_run(g)) {
        omv2_graph_end(g);
        err = "encoder graph compute failed";
        return false;
    }
    std::vector<float> lat((size_t) Z * G * G);
    ggml_backend_tensor_get(out, lat.data(), 0, lat.size() * sizeof(float));
    omv2_graph_end(g);

    for (int t = 0; t < G * G; ++t) {
        int32_t code = 0;
        for (int c = 0; c < Z; ++c) {
            const float v = lat[(size_t) c * G * G + t];
            if (v > 0.0f) code |= (1 << c);
        }
        codes[t] = code;
    }
    return true;
}

bool omv2_decode(omv2 * m, const int32_t * codes, uint8_t * rgb, std::string & err) {
    if (!m || !codes || !rgb) {
        err = "null decode request";
        return false;
    }
    const int S = m->image_size;
    const int G = m->grid;
    const int Z = m->z_channels;

    // LFQ latent values are the sign bits: +1 for bit 1, -1 for bit 0.
    std::vector<float> lat((size_t) Z * G * G);
    for (int t = 0; t < G * G; ++t) {
        const int32_t code = codes[t];
        for (int c = 0; c < Z; ++c) {
            lat[(size_t) c * G * G + t] = ((code >> c) & 1) ? 1.0f : -1.0f;
        }
    }
    std::vector<float> mean(Z, 0.0f), stdev(Z, 0.0f);
    for (int c = 0; c < Z; ++c) {
        const float * z = &lat[(size_t) c * G * G];
        double sum = 0.0;
        for (int i = 0; i < G * G; ++i) sum += z[i];
        const float mu = (float) (sum / (double) (G * G));
        double sq = 0.0;
        for (int i = 0; i < G * G; ++i) {
            const double d = (double) z[i] - (double) mu;
            sq += d * d;
        }
        const float var = (float) (sq / (double) (G * G));
        mean[c] = mu;
        stdev[c] = std::sqrt(var + 1e-6f);
    }

    std::vector<float> scale[5], bias[5];
    for (int lv = 0; lv < 5; ++lv) {
        const omv2_ada_w & a = m->ada[lv];
        scale[lv].resize(a.c);
        bias[lv].resize(a.c);
        for (int o = 0; o < a.c; ++o) {
            float sc = a.gb[o];
            float bi = a.bb[o];
            for (int k = 0; k < Z; ++k) {
                sc += a.gw[(size_t) o * Z + k] * stdev[k];
                bi += a.bw[(size_t) o * Z + k] * mean[k];
            }
            scale[lv][o] = sc;
            bias[lv][o] = bi;
        }
    }

    omv2_graph g;
    if (!omv2_graph_begin(g, m->backend)) {
        err = "decoder graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;
    ggml_tensor * latent = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G, G, Z, 1);
    ggml_set_input(latent);
    ggml_tensor * scale_in[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    ggml_tensor * bias_in[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    for (int lv = 0; lv < 5; ++lv) {
        scale_in[lv] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, m->ada[lv].c, 1);
        bias_in[lv]  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, m->ada[lv].c, 1);
        ggml_set_input(scale_in[lv]);
        ggml_set_input(bias_in[lv]);
    }
    ggml_tensor * out = build_decoder(m, ctx, latent, scale_in, bias_in);
    ggml_build_forward_expand(g.gf, out);
    if (!omv2_graph_alloc(g)) {
        omv2_graph_end(g);
        err = "decoder graph alloc failed";
        return false;
    }
    if (std::getenv("OMV2_PRINT_ALLOC")) {
        std::fprintf(stderr, "omv2 decode S=%d graph alloc = %.1f MiB\n", S,
                     (double) ggml_gallocr_get_buffer_size(g.allocr, 0) / 1048576.0);
        omv2_graph_end(g);
        err = "alloc only";
        return false;
    }
    ggml_backend_tensor_set(latent, lat.data(), 0, lat.size() * sizeof(float));
    for (int lv = 0; lv < 5; ++lv) {
        ggml_backend_tensor_set(scale_in[lv], scale[lv].data(), 0, scale[lv].size() * sizeof(float));
        ggml_backend_tensor_set(bias_in[lv], bias[lv].data(), 0, bias[lv].size() * sizeof(float));
    }
    if (!omv2_graph_run(g)) {
        omv2_graph_end(g);
        err = "decoder graph compute failed";
        return false;
    }
    std::vector<float> pix((size_t) 3 * S * S);
    ggml_backend_tensor_get(out, pix.data(), 0, pix.size() * sizeof(float));
    omv2_graph_end(g);

    for (int i = 0; i < S * S; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = pix[(size_t) c * S * S + i];
            if (v < -1.0f) v = -1.0f;
            if (v > 1.0f) v = 1.0f;
            float q = std::nearbyintf(v * 127.5f + 127.5f);
            if (q < 0.0f) q = 0.0f;
            if (q > 255.0f) q = 255.0f;
            rgb[(size_t) i * 3 + c] = (uint8_t) q;
        }
    }
    return true;
}
