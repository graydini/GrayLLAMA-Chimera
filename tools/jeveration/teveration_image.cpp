// Ported from Teveration (https://github.com/DmitrofNETDev/Teveration-2), Apache-2.0.
#include "teveration_image.h"
#include "teveration_util.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <fstream>

namespace tev {

// ---- loading ---------------------------------------------------------------------------------------------------------------
static std::vector<int32_t> kv_ints(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) fail(std::string("image GGUF lacks ") + key);
    const size_t n = gguf_get_arr_n(g, id);
    const int32_t * p = (const int32_t *) gguf_get_arr_data(g, id);
    return std::vector<int32_t>(p, p + n);
}

static std::vector<std::string> kv_strs(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) fail(std::string("image GGUF lacks ") + key);
    std::vector<std::string> out;
    const size_t n = gguf_get_arr_n(g, id);
    out.reserve(n);
    for (size_t i = 0; i < n; i++) out.emplace_back(gguf_get_arr_str(g, id, i));
    return out;
}

static uint32_t kv_u32(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) fail(std::string("image GGUF lacks ") + key);
    return gguf_get_val_u32(g, id);
}

static float kv_f32(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) fail(std::string("image GGUF lacks ") + key);
    return gguf_get_val_f32(g, id);
}

void ImageNet::load(const std::string & path, bool use_gpu, int n_threads) {
    backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) fail("no CPU backend");
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto set_n_threads = reg ? (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads") : nullptr;
        if (set_n_threads) {
            set_n_threads(backend_cpu, n_threads);
        }
    }
    if (use_gpu) {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!backend) backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        if (!backend) fail("no GPU backend for the Teveration image part (CPU fallback is disabled)");
    }
    std::vector<ggml_backend_t> backends;
    if (backend) backends.push_back(backend);
    else backend = backend_cpu;
    backends.push_back(backend_cpu);
    sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 16384, false, true);

    gguf_part_guard part_guard("image");
    ggml_context * meta = nullptr;
    gguf_init_params gp = {/*.no_alloc =*/ true, /*.ctx =*/ &meta};
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) fail("cannot read " + path);

    n_codes = (int) kv_u32(g, "teveration.num_codes");
    code_dim = (int) kv_u32(g, "teveration.code_dim");
    codebook_size = (int) kv_u32(g, "teveration.codebook_size");
    head_width = (int) kv_u32(g, "teveration.head.width");
    head_depth = (int) kv_u32(g, "teveration.head.depth");
    head_heads = (int) kv_u32(g, "teveration.head.heads");
    max_prompt_tokens = (int) kv_u32(g, "teveration.max_prompt_tokens");
    mask_prob = kv_f32(g, "teveration.mask_prob");
    state_noise = kv_f32(g, "teveration.state_noise");
    t2i_head = kv_ints(g, "teveration.t2i.head");
    t2i_tail = kv_ints(g, "teveration.t2i.tail");
    src_head = kv_ints(g, "teveration.src.head");
    src_mid = kv_ints(g, "teveration.src.mid");
    src_tail = kv_ints(g, "teveration.src.tail");
    i2i_tasks = kv_strs(g, "teveration.i2i.tasks");
    i2i_instruction = kv_strs(g, "teveration.i2i.instruction");
    i2i_decoder_text = kv_strs(g, "teveration.i2i.decoder_text");
    i2i_decoder_task = kv_ints(g, "teveration.i2i.decoder_task");
    dense_tasks = kv_strs(g, "teveration.dense.tasks");
    dense_instruction = kv_strs(g, "teveration.dense.instruction");
    dense_classes = kv_strs(g, "teveration.dense.classes");
    dense_channels = kv_ints(g, "teveration.dense.channels");
    dense_input_hw = kv_ints(g, "teveration.dense.input_hw");
    dense_cell = (int) kv_u32(g, "teveration.dense.cell");
    dense_sub = (int) kv_u32(g, "teveration.dense.sub");
    clip_vocab = kv_strs(g, "clip.vocab");
    clip_merges = kv_strs(g, "clip.merges");

    const int64_t n = gguf_get_n_tensors(g);
    ggml_init_params ip = {(size_t) (n + 1) * ggml_tensor_overhead(), nullptr, true};
    ctx_data = ggml_init(ip);
    // Storage-only F16: norms, biases (1-D) and the position tables may be stored in F16; they are widened to F32 on load
    // (the graphs add them with the CUDA add, which wants F32 operands), so the file is smaller and the math is unchanged.
    std::vector<bool> widen((size_t) n, false);
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(g, i);
        ggml_tensor * m = ggml_get_tensor(meta, name);
        const std::string s = name;
        widen[i] = m->type == GGML_TYPE_F16 && (ggml_n_dims(m) == 1 || s == "head.pos" || s.find("positional_embedding") != std::string::npos);
        ggml_tensor * t = widen[i] ? ggml_new_tensor(ctx_data, GGML_TYPE_F32, GGML_MAX_DIMS, m->ne) : ggml_dup_tensor(ctx_data, m);
        ggml_set_name(t, name);
        tensors[name] = t;
    }
    buf = ggml_backend_alloc_ctx_tensors(ctx_data, backend);
    if (!buf) fail("cannot allocate the image weights");
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(path, std::ios::binary);
    std::vector<char> tmp;
    const size_t base = gguf_get_data_offset(g);
    std::vector<float> wide;
    for (int64_t i = 0; i < n; i++) {
        ggml_tensor * t = tensors[gguf_get_tensor_name(g, i)];
        const size_t nb = gguf_get_tensor_size(g, i);
        tmp.resize(nb);
        fin.seekg((std::streamoff) (base + gguf_get_tensor_offset(g, i)));
        fin.read(tmp.data(), (std::streamsize) nb);
        if (!fin) fail("truncated tensor data in " + path);
        if (widen[i]) {
            wide.resize((size_t) ggml_nelements(t));
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) tmp.data(), wide.data(), (int64_t) wide.size());
            ggml_backend_tensor_set(t, wide.data(), 0, ggml_nbytes(t));
        } else {
            ggml_backend_tensor_set(t, tmp.data(), 0, nb);
        }
    }
    gguf_free(g);
    ggml_free(meta);

    codebook = host("gen.codebook");
    codebook_std = host("gen.codebook_std");
    mask_emb = host("gen.mask_emb");
    z_in_w = host("gen.z_in.weight");
    z_in_b = host("gen.z_in.bias");
    z_pos = host("gen.z_pos");
    tc = host("gen.tc");
    ada = host("head.ada");
    ada_f = host("head.ada_f");
    if (has("gen.dense_queries")) dense_queries = host("gen.dense_queries");      // absent in a text-to-image-only file
    clip_pos = host("clip.positional_embedding");
    hidden = (int) z_in_b.size();
    dec_width = (int) get("decoder.ln_pre.weight")->ne[0];
    text_width = (int) get("clip.ln_final.weight")->ne[0];
    dec_layers = 0;
    while (has("decoder.transformer." + std::to_string(dec_layers) + ".ln_1.weight")) dec_layers++;
    clip_layers = 0;
    while (has("clip.transformer.resblocks." + std::to_string(clip_layers) + ".ln_1.weight")) clip_layers++;
    dec_heads = dec_width / 64;
    clip_heads = text_width / 64;

    // the decoder's constant tokens: [class] + 1024 mask tokens, with their positions
    const std::vector<float> cls = host("decoder.class_embedding"), pos = host("decoder.positional_embedding"), mk = host("decoder.mask_token");
    const size_t np = pos.size() / dec_width;
    dec_mask_tokens.resize(pos.size());
    for (size_t i = 0; i < np; i++)
        for (int d = 0; d < dec_width; d++)
            dec_mask_tokens[i * dec_width + d] = (i == 0 ? cls[d] : mk[d]) + pos[i * dec_width + d];
}

ImageNet::~ImageNet() {
    if (sched) ggml_backend_sched_free(sched);
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx_data) ggml_free(ctx_data);
    if (backend && backend != backend_cpu) ggml_backend_free(backend);
    if (backend_cpu) ggml_backend_free(backend_cpu);
}

std::string ImageNet::backend_name() const { return ggml_backend_name(backend); }

ggml_tensor * ImageNet::get(const std::string & name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) fail("image GGUF lacks tensor " + name);
    return it->second;
}

std::vector<float> ImageNet::host(const std::string & name) const {
    ggml_tensor * t = get(name);
    const size_t nb = ggml_nbytes(t);
    const int64_t ne = ggml_nelements(t);
    std::vector<float> out((size_t) ne);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, nb);
        return out;
    }
    std::vector<uint8_t> raw(nb);
    ggml_backend_tensor_get(t, raw.data(), 0, nb);
    if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), ne);
    } else {
        const ggml_type_traits * tt = ggml_get_type_traits(t->type);
        if (!tt->to_float) fail("cannot read tensor type of " + name);
        tt->to_float(raw.data(), out.data(), ne);
    }
    return out;
}

// ---- graphs -----------------------------------------------------------------------------------------------------------------
struct ImageNet::Graph {
    static constexpr int N = 16384;
    std::vector<uint8_t> mem;
    ggml_context * ctx;
    ggml_cgraph * gf;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;

    Graph() : mem(ggml_tensor_overhead() * N + ggml_graph_overhead_custom(N, false)) {
        ggml_init_params ip = {mem.size(), mem.data(), true};
        ctx = ggml_init(ip);
        gf = ggml_new_graph_custom(ctx, N, false);
    }
    ~Graph() { ggml_free(ctx); }

    ggml_tensor * input(std::vector<float> data, int64_t d0, int64_t d1 = 1, int64_t d2 = 1, int64_t d3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d0, d1, d2, d3);
        if ((int64_t) data.size() != d0 * d1 * d2 * d3) fail("graph input of the wrong size");
        ggml_set_input(t);
        inputs.emplace_back(t, std::move(data));
        return t;
    }
};

std::vector<float> ImageNet::run(Graph & g, ggml_tensor * out) {
    ggml_set_output(out);
    ggml_build_forward_expand(g.gf, out);
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) fail("cannot allocate a compute graph");
    for (auto & in : g.inputs) ggml_backend_tensor_set(in.first, in.second.data(), 0, ggml_nbytes(in.first));
    if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) fail("graph compute failed");
    std::vector<float> res((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

// position tables may be stored in F16 (or quantized): the CUDA add wants both operands in F32
static ggml_tensor * f32(ggml_context * c, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32);
}

static ggml_tensor * lin(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(c, w, x);
    return b ? ggml_add(c, y, b) : y;
}

static ggml_tensor * layer_norm(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

// self-attention from a packed projection qkv [3 d, n] (q, k, v stacked along the features, heads major inside each)
static ggml_tensor * attention(ggml_context * c, ggml_tensor * qkv, int d, int heads, ggml_tensor * mask) {
    const int64_t n = qkv->ne[1];
    const int hd = d / heads;
    auto part = [&](int k) {
        ggml_tensor * v = ggml_view_2d(c, qkv, d, n, qkv->nb[1], (size_t) k * d * sizeof(float));
        return ggml_reshape_3d(c, ggml_cont(c, v), hd, heads, n);
    };
    ggml_tensor * q = ggml_permute(c, part(0), 0, 2, 1, 3);                      // [hd, n, heads]
    ggml_tensor * k = ggml_permute(c, part(1), 0, 2, 1, 3);
    ggml_tensor * v = ggml_cont(c, ggml_permute(c, part(2), 1, 2, 0, 3));        // [n, hd, heads]
    ggml_tensor * kq = ggml_mul_mat(c, k, q);                                    // [n_k, n_q, heads]
    kq = ggml_soft_max_ext(c, kq, mask, 1.0f / std::sqrt((float) hd), 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(c, v, kq);                                  // [hd, n_q, heads]
    return ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), d, n);
}

// ---- generator side ---------------------------------------------------------------------------------------------------------
std::vector<float> ImageNet::decision_inputs(const std::vector<float> & state, int k_masked) const {
    std::vector<float> out((size_t) n_codes * hidden);
    const float * tck = tc.data() + (size_t) k_masked * hidden;
    parallel_for(n_codes, [&](int i) {
        const float * s = state.data() + (size_t) i * code_dim;
        float * o = out.data() + (size_t) i * hidden;
        for (int h = 0; h < hidden; h++) {
            const float * w = z_in_w.data() + (size_t) h * code_dim;
            float acc = z_in_b[h];
            for (int d = 0; d < code_dim; d++) acc += w[d] * s[d];
            o[h] = acc + z_pos[(size_t) i * hidden + h] + tck[h];
        }
    });
    return out;
}

std::vector<float> ImageNet::code_logits(const std::vector<float> & hq, const std::vector<float> & state, int k_masked) {
    Graph g;
    ggml_context * c = g.ctx;
    const int W = head_width;
    // adaLN rows of this masked share: per block [shift1, scale1, gate1, shift2, scale2, gate2], stored as (1 + scale)
    std::vector<float> a((size_t) head_depth * 6 * W), af((size_t) 2 * W);
    for (int b = 0; b < head_depth; b++) {
        const float * src = ada.data() + ((size_t) b * (n_codes + 1) + k_masked) * 6 * W;
        for (int j = 0; j < 6; j++)
            for (int d = 0; d < W; d++) a[((size_t) b * 6 + j) * W + d] = src[(size_t) j * W + d] + ((j == 1 || j == 4) ? 1.0f : 0.0f);
    }
    for (int d = 0; d < W; d++) {
        af[d] = ada_f[(size_t) k_masked * 2 * W + d];
        af[W + d] = ada_f[(size_t) k_masked * 2 * W + W + d] + 1.0f;
    }
    ggml_tensor * h = g.input(hq, hidden, n_codes);
    ggml_tensor * st = g.input(state, code_dim, n_codes);
    ggml_tensor * A = g.input(a, W, head_depth * 6);
    ggml_tensor * AF = g.input(af, W, 2);
    auto row = [&](ggml_tensor * t, int j) { return ggml_view_1d(c, t, W, (size_t) j * W * sizeof(float)); };

    ggml_tensor * x = ggml_add(c, lin(c, h, get("head.inp.weight"), get("head.inp.bias")), lin(c, st, get("head.zin.weight"), get("head.zin.bias")));
    x = ggml_add(c, x, f32(c, get("head.pos")));
    for (int b = 0; b < head_depth; b++) {
        const std::string p = "head.blocks." + std::to_string(b) + ".";
        ggml_tensor * y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), row(A, b * 6 + 1)), row(A, b * 6 + 0));
        y = attention(c, lin(c, y, get(p + "qkv.weight"), get(p + "qkv.bias")), W, head_heads, nullptr);
        y = lin(c, y, get(p + "proj.weight"), get(p + "proj.bias"));
        x = ggml_add(c, x, ggml_mul(c, y, row(A, b * 6 + 2)));
        y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), row(A, b * 6 + 4)), row(A, b * 6 + 3));
        y = lin(c, y, get(p + "mlp.0.weight"), get(p + "mlp.0.bias"));
        y = lin(c, ggml_gelu(c, y), get(p + "mlp.2.weight"), get(p + "mlp.2.bias"));
        x = ggml_add(c, x, ggml_mul(c, y, row(A, b * 6 + 5)));
    }
    ggml_tensor * u = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), row(AF, 1)), row(AF, 0));
    ggml_tensor * proj = lin(c, u, get("head.out.weight"), get("head.out.bias"));
    ggml_tensor * logits = ggml_add(c, lin(c, proj, get("code_head.weight"), get("code_head.bias")),
                                    lin(c, u, get("code_wide.weight"), get("code_wide.bias")));
    return run(g, logits);
}

std::vector<float> ImageNet::dense_inputs(const std::vector<float> & vis, int n) {
    Graph g;
    if (dense_queries.empty()) fail("this model has no dense heads (a text-to-image-only file)");
    ggml_tensor * v = g.input(vis, hidden, n);
    ggml_tensor * q = g.input(dense_queries, hidden, n);
    return run(g, ggml_add(g.ctx, q, lin(g.ctx, v, get("dense_q_vis.weight"), get("dense_q_vis.bias"))));
}

std::vector<float> ImageNet::dense_readout(const std::string & task, const std::vector<float> & hq, int gh, int gw, int & channels) {
    const int n = gh * gw, p = dense_sub, w = 2 * p;
    const std::string pre = "dense_heads." + task + ".";
    std::vector<float> o;
    {
        Graph g;
        ggml_tensor * y = lin(g.ctx, g.input(hq, hidden, n), get(pre + "0.weight"), get(pre + "0.bias"));
        y = lin(g.ctx, ggml_silu(g.ctx, y), get(pre + "2.weight"), get(pre + "2.bias"));
        channels = (int) (y->ne[0] / (w * w));
        o = run(g, y);                                                  // [n, w * w * C], feature = (wy * w + wx) * C + ch
    }
    // each query predicts a window of 2 x 2 cells centred on its own cell; overlapping windows are blended with a tent
    const int C = channels, H = gh * p, Wd = gw * p, pad = p / 2;
    std::vector<float> tent(w), num((size_t) C * H * Wd, 0.0f), den((size_t) H * Wd, 0.0f);
    for (int i = 0; i < w; i++) tent[i] = 1.0f - std::fabs(i + 0.5f - p) / p;
    for (int ly = 0; ly < gh; ly++)
        for (int lx = 0; lx < gw; lx++) {
            const float * q = o.data() + (size_t) (ly * gw + lx) * w * w * C;
            for (int wy = 0; wy < w; wy++) {
                const int Y = ly * p - pad + wy;
                if (Y < 0 || Y >= H) continue;
                for (int wx = 0; wx < w; wx++) {
                    const int X = lx * p - pad + wx;
                    if (X < 0 || X >= Wd) continue;
                    const float k = tent[wy] * tent[wx];
                    den[(size_t) Y * Wd + X] += k;
                    for (int ch = 0; ch < C; ch++) num[((size_t) ch * H + Y) * Wd + X] += k * q[(size_t) (wy * w + wx) * C + ch];
                }
            }
        }
    for (int ch = 0; ch < C; ch++)
        for (size_t i = 0; i < (size_t) H * Wd; i++) num[(size_t) ch * H * Wd + i] /= den[i];
    return num;
}

// ---- decoder side -----------------------------------------------------------------------------------------------------------
std::vector<float> ImageNet::text_guidance(const std::vector<int32_t> & ids) {
    const int n = (int) ids.size(), W = text_width;
    static std::vector<float> emb;                                       // the token table on the host, read once
    if (emb.empty()) emb = host("clip.token_embedding.weight");
    std::vector<float> x((size_t) n * W), mask((size_t) n * n, 0.0f);
    for (int i = 0; i < n; i++)
        for (int d = 0; d < W; d++) x[(size_t) i * W + d] = emb[(size_t) ids[i] * W + d] + clip_pos[(size_t) i * W + d];
    for (int q = 0; q < n; q++)
        for (int k = q + 1; k < n; k++) mask[(size_t) q * n + k] = -INFINITY;       // causal: a query sees keys k <= q
    Graph g;
    ggml_context * c = g.ctx;
    ggml_tensor * cur = g.input(x, W, n);
    ggml_tensor * m = g.input(mask, n, n);
    for (int l = 0; l < clip_layers; l++) {
        const std::string p = "clip.transformer.resblocks." + std::to_string(l) + ".";
        ggml_tensor * y = layer_norm(c, cur, get(p + "ln_1.weight"), get(p + "ln_1.bias"), 1e-5f);
        y = attention(c, lin(c, y, get(p + "attn.in_proj_weight"), get(p + "attn.in_proj_bias")), W, clip_heads, m);
        cur = ggml_add(c, cur, lin(c, y, get(p + "attn.out_proj.weight"), get(p + "attn.out_proj.bias")));
        y = layer_norm(c, cur, get(p + "ln_2.weight"), get(p + "ln_2.bias"), 1e-5f);
        y = lin(c, y, get(p + "mlp.c_fc.weight"), get(p + "mlp.c_fc.bias"));
        cur = ggml_add(c, cur, lin(c, ggml_gelu_quick(c, y), get(p + "mlp.c_proj.weight"), get(p + "mlp.c_proj.bias")));
    }
    return run(g, layer_norm(c, cur, get("clip.ln_final.weight"), get("clip.ln_final.bias"), 1e-5f));
}

std::vector<float> ImageNet::decode(const std::vector<int32_t> & codes, const std::vector<float> & tg,
                                    const std::vector<float> * source, int task) {
    const int W = dec_width, n_lat = n_codes, n_txt = (int) (tg.size() / text_width);
    const int n_patch = (int) (dec_mask_tokens.size() / W) - 1, grid = (int) std::lround(std::sqrt((double) n_patch));
    const int size = grid * 16;
    std::vector<float> z((size_t) n_lat * code_dim);
    for (int i = 0; i < n_lat; i++) memcpy(&z[(size_t) i * code_dim], &codebook[(size_t) codes[i] * code_dim], code_dim * sizeof(float));
    std::vector<float> tokens;
    {
        Graph g;
        ggml_context * c = g.ctx;
        auto D = [&](const std::string & s) { return get("decoder." + s); };
        ggml_tensor * lat = ggml_add(c, lin(c, g.input(z, code_dim, n_lat), D("decoder_embed.weight"), D("decoder_embed.bias")),
                                     f32(c, D("latent_token_positional_embedding")));
        ggml_tensor * txt = ggml_add(c, lin(c, g.input(tg, text_width, n_txt), D("text_guidance_proj.weight"), D("text_guidance_proj.bias")),
                                     f32(c, D("text_guidance_positional_embedding")));
        ggml_tensor * x = ggml_concat(c, ggml_concat(c, g.input(dec_mask_tokens, W, n_patch + 1), lat, 1), txt, 1);
        x = layer_norm(c, x, D("ln_pre.weight"), D("ln_pre.bias"), 1e-5f);
        const int64_t n = x->ne[1];

        ggml_tensor * ce = nullptr;                                       // the source image as one feature per patch [W, n_patch]
        if (source) {
            ggml_tensor * im = g.input(*source, size, size, 3, 1);        // ggml: [width, height, channels, batch]
            auto conv = [&](ggml_tensor * t, int idx, int s, int pad) {
                const std::string p = "cond_in." + std::to_string(idx) + ".";
                ggml_tensor * b = D(p + "bias");
                t = ggml_conv_2d(c, D(p + "weight"), t, s, s, pad, pad, 1, 1);
                return ggml_add(c, t, ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1));
            };
            ggml_tensor * t = ggml_gelu_erf(c, conv(im, 0, 2, 1));
            t = ggml_gelu_erf(c, conv(t, 2, 2, 1));
            t = ggml_gelu_erf(c, conv(t, 4, 2, 1));
            t = conv(t, 6, 2, 0);                                         // [grid, grid, W, 1]
            ce = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, t, n_patch, W)));          // [W, n_patch], raster order
            std::vector<float> te = host("decoder.cond_task.weight");
            ce = ggml_add(c, ce, g.input(std::vector<float>(te.begin() + (size_t) task * W, te.begin() + (size_t) (task + 1) * W), W));
        }
        int gate = 0;
        for (int l = 0; l < dec_layers; l++) {
            const std::string p = "transformer." + std::to_string(l) + ".";
            ggml_tensor * x_in = x;
            ggml_tensor * y = layer_norm(c, x, D(p + "ln_1.weight"), D(p + "ln_1.bias"), 1e-5f);
            y = attention(c, lin(c, y, D(p + "attn.in_proj_weight"), D(p + "attn.in_proj_bias")), W, dec_heads, nullptr);
            x = ggml_add(c, x, lin(c, y, D(p + "attn.out_proj.weight"), D(p + "attn.out_proj.bias")));
            y = layer_norm(c, x, D(p + "ln_2.weight"), D(p + "ln_2.bias"), 1e-5f);
            y = lin(c, y, D(p + "mlp.c_fc.weight"), D(p + "mlp.c_fc.bias"));
            x = ggml_add(c, x, lin(c, ggml_gelu_erf(c, y), D(p + "mlp.c_proj.weight"), D(p + "mlp.c_proj.bias")));
            if (source && (l + 1) % 4 == 0) {
                // gated branch: part of every patch token is replaced by the source feature of its patch
                const std::string q = "cond_gates." + std::to_string(gate++) + ".";
                auto patches = [&](ggml_tensor * t) { return ggml_cont(c, ggml_view_2d(c, t, W, n_patch, t->nb[1], t->nb[1])); };
                ggml_tensor * xp = patches(x);
                ggml_tensor * sx = ggml_sigmoid(c, lin(c, patches(x_in), D(q + "gx.weight"), D(q + "gx.bias")));
                ggml_tensor * sc = ggml_sigmoid(c, lin(c, ce, D(q + "gc.weight"), D(q + "gc.bias")));
                ggml_tensor * hq = ggml_add(c, ggml_sub(c, xp, ggml_mul(c, xp, sx)), ggml_mul(c, lin(c, ce, D(q + "proj.weight"), D(q + "proj.bias")), sc));
                ggml_tensor * first = ggml_cont(c, ggml_view_2d(c, x, W, 1, x->nb[1], 0));
                ggml_tensor * rest = ggml_cont(c, ggml_view_2d(c, x, W, n - 1 - n_patch, x->nb[1], (size_t) (1 + n_patch) * x->nb[1]));
                x = ggml_concat(c, ggml_concat(c, first, hq, 1), rest, 1);
            }
        }
        ggml_tensor * out = ggml_cont(c, ggml_view_2d(c, x, W, n_patch, x->nb[1], x->nb[1]));
        out = layer_norm(c, out, D("ln_post.weight"), D("ln_post.bias"), 1e-5f);
        tokens = run(g, lin(c, out, D("ffn.0.weight"), D("ffn.0.bias")));              // [n_patch, 16 * 16 * 3]
    }
    // patches to pixels: feature = (py * 16 + px) * 3 + channel
    std::vector<float> img((size_t) 3 * size * size);
    for (int gy = 0; gy < grid; gy++)
        for (int gx = 0; gx < grid; gx++) {
            const float * t = tokens.data() + (size_t) (gy * grid + gx) * 768;
            for (int py = 0; py < 16; py++)
                for (int px = 0; px < 16; px++)
                    for (int ch = 0; ch < 3; ch++)
                        img[((size_t) ch * size + gy * 16 + py) * size + gx * 16 + px] = t[(py * 16 + px) * 3 + ch];
        }
    // the final 3 x 3 convolution over the three channels
    const std::vector<float> cw = host("decoder.conv_out.weight"), cbias = host("decoder.conv_out.bias");
    std::vector<float> out((size_t) 3 * size * size);
    parallel_for(3 * size, [&](int oy) {
            const int o = oy / size, y = oy % size;
            for (int x = 0; x < size; x++) {
                float acc = cbias[o];
                for (int i = 0; i < 3; i++)
                    for (int ky = 0; ky < 3; ky++) {
                        const int yy = y + ky - 1;
                        if (yy < 0 || yy >= size) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            const int xx = x + kx - 1;
                            if (xx < 0 || xx >= size) continue;
                            acc += cw[((o * 3 + i) * 3 + ky) * 3 + kx] * img[((size_t) i * size + yy) * size + xx];
                        }
                    }
                out[((size_t) o * size + y) * size + x] = acc;
            }
    });
    return out;
}

}  // namespace tev
