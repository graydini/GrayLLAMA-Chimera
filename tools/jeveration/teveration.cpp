// Native Teveration-2 single-file runtime for GrayLLAMA-Chimera.
// Backbone, adapter, vision and image runtime ported from Teveration
// (https://github.com/DmitrofNETDev/Teveration-2, Apache-2.0) and adapted to
// GrayLLAMA's llama.cpp / mtmd stack and extended batch API.
#include "teveration.h"

#include "teveration_clip_bpe.h"
#include "teveration_image.h"
#include "teveration_util.h"

#include "llama.h"
#include "gguf.h"
#include "mtmd.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tev {

// ---- random numbers ---------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (auto & v : s) {
            seed += 0x9E3779B97F4A7C15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            v = z ^ (z >> 31);
        }
    }
    uint64_t next() {
        auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
        const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }
    double uniform() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double u1 = 1.0 - uniform(), u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

struct Image {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

struct DenseResult {
    int width = 0, height = 0;
    std::vector<uint8_t> seg;
    std::vector<float> depth;
    std::vector<float> normal;
};

static Image to_image(const std::vector<float> & chw, int size) {
    Image im;
    im.width = im.height = size;
    im.rgb.resize((size_t) size * size * 3);
    for (int c = 0; c < 3; c++) {
        for (size_t i = 0; i < (size_t) size * size; i++) {
            const float v = std::min(1.0f, std::max(0.0f, chw[(size_t) c * size * size + i]));
            im.rgb[i * 3 + c] = (uint8_t) std::lround(v * 255.0f);
        }
    }
    return im;
}

// bilinear with half-pixel centres on float planes [C, H, W] (PyTorch F.interpolate, align_corners = False)
static std::vector<float> interp(const std::vector<float> & src, int C, int H, int W, int oh, int ow) {
    std::vector<float> out((size_t) C * oh * ow);
    for (int y = 0; y < oh; y++) {
        const float fy = std::max(0.0f, (y + 0.5f) * H / oh - 0.5f);
        const int y0 = std::min((int) fy, H - 1), y1 = std::min(y0 + 1, H - 1);
        const float wy = fy - y0;
        for (int x = 0; x < ow; x++) {
            const float fx = std::max(0.0f, (x + 0.5f) * W / ow - 0.5f);
            const int x0 = std::min((int) fx, W - 1), x1 = std::min(x0 + 1, W - 1);
            const float wx = fx - x0;
            for (int c = 0; c < C; c++) {
                const float * p = src.data() + (size_t) c * H * W;
                out[((size_t) c * oh + y) * ow + x] = (1 - wy) * ((1 - wx) * p[(size_t) y0 * W + x0] + wx * p[(size_t) y0 * W + x1])
                                                    + wy * ((1 - wx) * p[(size_t) y1 * W + x0] + wx * p[(size_t) y1 * W + x1]);
            }
        }
    }
    return out;
}

static std::vector<float> to_planes(const Image & im) {
    std::vector<float> p((size_t) 3 * im.width * im.height);
    for (size_t i = 0; i < (size_t) im.width * im.height; i++)
        for (int c = 0; c < 3; c++) p[(size_t) c * im.width * im.height + i] = im.rgb[i * 3 + c];
    return p;
}

static Image resize_bilinear(const Image & src, int width, int height) {
    const std::vector<float> p = interp(to_planes(src), 3, src.height, src.width, height, width);
    Image im;
    im.width = width;
    im.height = height;
    im.rgb.resize((size_t) width * height * 3);
    for (size_t i = 0; i < (size_t) width * height; i++)
        for (int c = 0; c < 3; c++) im.rgb[i * 3 + c] = (uint8_t) std::min(255L, std::max(0L, std::lround(p[(size_t) c * width * height + i])));
    return im;
}

static Image center_square(const Image & src, int size) {
    if (src.width == size && src.height == size) return src;
    // shrink by whole factors first (box filter), so that the final bilinear step never skips pixels
    Image cur = src;
    while (std::min(cur.width, cur.height) >= 2 * size) {
        Image h;
        h.width = cur.width / 2;
        h.height = cur.height / 2;
        h.rgb.resize((size_t) h.width * h.height * 3);
        for (int y = 0; y < h.height; y++)
            for (int x = 0; x < h.width; x++)
                for (int c = 0; c < 3; c++) {
                    const int a = cur.rgb[((size_t) (2 * y) * cur.width + 2 * x) * 3 + c], b = cur.rgb[((size_t) (2 * y) * cur.width + 2 * x + 1) * 3 + c];
                    const int d = cur.rgb[((size_t) (2 * y + 1) * cur.width + 2 * x) * 3 + c], e = cur.rgb[((size_t) (2 * y + 1) * cur.width + 2 * x + 1) * 3 + c];
                    h.rgb[((size_t) y * h.width + x) * 3 + c] = (uint8_t) ((a + b + d + e + 2) / 4);
                }
        cur = h;
    }
    const double s = (double) size / std::min(cur.width, cur.height);
    const int w = std::max(size, (int) std::lround(cur.width * s)), hh = std::max(size, (int) std::lround(cur.height * s));
    const Image r = resize_bilinear(cur, w, hh);
    Image out;
    out.width = out.height = size;
    out.rgb.resize((size_t) size * size * 3);
    const int l = (w - size) / 2, t = (hh - size) / 2;
    for (int y = 0; y < size; y++)
        std::memcpy(&out.rgb[(size_t) y * size * 3], &r.rgb[((size_t) (y + t) * w + l) * 3], (size_t) size * 3);
    return out;
}

static Image to_gray(const Image & src) {
    Image g = src;
    for (size_t i = 0; i < (size_t) src.width * src.height; i++) {
        const double y = 0.299 * src.rgb[i * 3] + 0.587 * src.rgb[i * 3 + 1] + 0.114 * src.rgb[i * 3 + 2];
        const uint8_t v = (uint8_t) std::min(255.0, std::max(0.0, std::nearbyint(y)));
        g.rgb[i * 3] = g.rgb[i * 3 + 1] = g.rgb[i * 3 + 2] = v;
    }
    return g;
}

// ---- backbone ---------------------------------------------------------------------------------------------------------------
struct Segment {
    std::vector<llama_token> tokens;
    std::vector<float>       embd;
    std::vector<int32_t>     pos; // [n * 3] (t, h, w) triples
    size_t size(int n_embd) const { return tokens.empty() ? embd.size() / (size_t) n_embd : tokens.size(); }
};

struct Backbone {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_adapter_lora * lora = nullptr;
    llama_batch_ext * batch = nullptr;
    bool owns_model = false;
    int n_embd = 0;

    void load(const std::string & model_path, const std::string & adapter_path, llama_model * shared_model,
              int n_gpu_layers, int n_threads, bool use_gpu) {
        if (shared_model) {
            model = shared_model;
            owns_model = false;
        } else {
            gguf_part_guard guard("backbone");
            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = use_gpu ? (n_gpu_layers < 0 ? 999 : n_gpu_layers) : 0;
            model = llama_model_load_from_file(model_path.c_str(), mp);
            if (!model) fail("cannot load the Teveration backbone from " + model_path);
            owns_model = true;
        }
        n_embd = llama_model_n_embd(model);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 1024;                        // prefix + up to 432 decision tokens
        cp.n_batch = 512;
        cp.n_ubatch = 512;                      // the decision block must be one physical batch
        cp.n_outputs_max = 432;
        cp.n_seq_max = 1;
        cp.n_threads = n_threads;
        cp.n_threads_batch = n_threads;
        cp.embeddings = true;
        cp.embeddings_only = true;              // hidden states only, skip the LM head
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.no_perf = true;
        // Plain attention by default: Teveration disables the fused flash-attention path unless TEVERATION_FLASH_ATTN is set.
        const char * fa = std::getenv("TEVERATION_FLASH_ATTN");
        cp.flash_attn_type = fa && std::atoi(fa) != 0 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) fail("cannot create the Teveration backbone context");
        batch = llama_batch_ext_init(ctx);
        if (!batch) fail("cannot create the Teveration backbone batch");

        if (!adapter_path.empty()) {
            gguf_part_guard guard("adapter");
            lora = llama_adapter_lora_init(model, adapter_path.c_str());
            if (!lora) fail("cannot load the Teveration adapter from " + adapter_path);
            float scale = 1.0f;
            if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) fail("cannot apply the Teveration adapter");
        }
    }

    ~Backbone() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (lora) llama_adapter_lora_free(lora);
        if (owns_model && model) llama_model_free(model);
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        std::vector<llama_token> out(text.size() + 8);
        int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, false);
        if (n < 0) {
            out.resize((size_t) -n);
            n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, false);
        }
        out.resize((size_t) std::max(n, 0));
        return out;
    }

    static std::vector<int32_t> text_pos(int first, int n) {
        std::vector<int32_t> p((size_t) n * 3);
        for (int i = 0; i < n; i++) p[i * 3] = p[i * 3 + 1] = p[i * 3 + 2] = first + i;
        return p;
    }

    int decode_tokens(const std::vector<llama_token> & tokens, const std::vector<int32_t> & pos3) {
        const int n = (int) tokens.size();
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (idx < 0) return -1;
            llama_pos p = (llama_pos) pos3[(size_t) i * 3]; // a text token has t = h = w
            if (!llama_batch_ext_set_pos(batch, idx, &p)) return -1;
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }

    int decode_embd(const float * embd, const int32_t * pos3, int n, bool outputs) {
        const size_t D = (size_t) n_embd;
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            llama_embd em;
            em.data = embd + (size_t) i * D;
            em.n_rows = 1;
            em.n_embd = D;
            int32_t idx = llama_batch_ext_add_embd(batch, 0, em);
            if (idx < 0) return -1;
            llama_pos pos4[4] = { (llama_pos) pos3[(size_t) i * 3], (llama_pos) pos3[(size_t) i * 3 + 1],
                                  (llama_pos) pos3[(size_t) i * 3 + 2], 0 };
            if (!llama_batch_ext_set_pos(batch, idx, pos4)) return -1;
            if (outputs && !llama_batch_ext_set_output_embd(batch, idx, true)) return -1;
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }

    std::vector<float> forward(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_set_causal_attn(ctx, true);
        for (const Segment & s : prefix) {
            const int n = (int) s.size(n_embd);
            if (n == 0) continue;
            const int rc = s.tokens.empty() ? decode_embd(s.embd.data(), s.pos.data(), n, false)
                                            : decode_tokens(s.tokens, s.pos);
            if (rc != 0) fail("Teveration backbone: the prefix failed to decode (" + std::to_string(rc) + ")");
        }
        // the decision tokens: one physical batch without the causal mask, so every one sees the prefix and all the others
        const int n = (int) (block.size() / (size_t) n_embd);
        llama_set_causal_attn(ctx, false);
        const int rc = decode_embd(block.data(), block_pos.data(), n, true);
        llama_set_causal_attn(ctx, true);
        if (rc != 0) fail("Teveration backbone: the decision tokens failed to decode (" + std::to_string(rc) + ")");
        std::vector<float> out((size_t) n * n_embd);
        for (int i = 0; i < n; i++) {
            const float * e = llama_get_embeddings_ith(ctx, i);
            if (!e) fail("Teveration backbone: no hidden state for decision token " + std::to_string(i));
            std::memcpy(out.data() + (size_t) i * n_embd, e, (size_t) n_embd * sizeof(float));
        }
        return out;
    }
};

// ---- model ------------------------------------------------------------------------------------------------------------------
struct Options {
    std::string model_path;
    llama_model * shared_model = nullptr;
    bool gpu = true;
    int n_gpu_layers = 99;
    int threads = 0;
};

static void set_env_default(const char * name, const char * value) {
    if (std::getenv(name)) return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct Teveration {
    Backbone bb;
    ImageNet net;
    ClipBpe bpe;
    mtmd_context * vision = nullptr;
    Options opt;
    tev_single_info info;

    void load(const Options & o) {
        opt = o;
        if (!tev_is_single_file(opt.model_path, &info)) fail(opt.model_path + " is not a Teveration single-file model");
        // GrayLLAMA's CUDA Q4_0/Q8_0 MMQ tiles are not repeatable for the adapter weights; keep the dequantize +
        // cuBLAS route unless the operator overrides it. PTQ1_0 keeps GrayLLAMA's default (its MMQ path is the more
        // accurate one on this fork).
        set_env_default("GGML_CUDA_Q_MMQ_MAX_BATCH", "0");

        // ImageNet::load selects the "image" part by itself.
        net.load(opt.model_path, opt.gpu, opt.threads);
        bpe.init(net.clip_vocab, net.clip_merges);
        // Backbone and adapter loaders select their own part when given the one-file model.
        bb.load(opt.model_path, opt.model_path, opt.shared_model, opt.n_gpu_layers, opt.threads, opt.gpu);
        if (bb.n_embd != net.hidden) fail("the backbone and the image part of " + opt.model_path + " do not belong together");

        if (info.has_mmproj) {
            if (opt.gpu && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) &&
                    !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                fail("no GPU backend for the Teveration vision tower (CPU fallback is disabled)");
            }
            // the shared mtmd model loader reads the mmproj part of the same file and builds the Qwen3-VL style
            // vision tower and merger; it runs with plain attention unless TEVERATION_FLASH_ATTN is set
            gguf_part_guard guard("mmproj");
            mtmd_context_params cp = mtmd_context_params_default();
            cp.use_gpu = opt.gpu;
            cp.n_threads = opt.threads;
            cp.print_timings = false;
            cp.warmup = false;
            const char * fa = std::getenv("TEVERATION_FLASH_ATTN");
            cp.flash_attn_type = fa && std::atoi(fa) != 0 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            vision = mtmd_init_from_file(opt.model_path.c_str(), bb.model, cp);
            if (!vision) fail("cannot load the Teveration vision tower from " + opt.model_path);
            if (!mtmd_support_vision(vision)) {
                mtmd_free(vision);
                vision = nullptr;
                fail("the mmproj part of " + opt.model_path + " has no vision encoder");
            }
        }
    }

    ~Teveration() {
        if (vision) mtmd_free(vision);
    }

    void sample_state(Rng & rng, std::vector<float> & state, int & k_masked) const {
        const int n = net.n_codes, d = net.code_dim;
        std::vector<uint8_t> masked(n);
        std::vector<int> code(n);
        k_masked = 0;
        for (int i = 0; i < n; i++) k_masked += (masked[i] = rng.uniform() < net.mask_prob);
        for (int i = 0; i < n; i++) code[i] = (int) (rng.next() % (uint64_t) net.codebook_size);
        state.resize((size_t) n * d);
        const float keep = std::sqrt(1.0f - net.state_noise * net.state_noise);
        for (int i = 0; i < n; i++) {
            const float * src = masked[i] ? net.mask_emb.data() : net.codebook_std.data() + (size_t) code[i] * d;
            for (int j = 0; j < d; j++) state[(size_t) i * d + j] = keep * src[j] + net.state_noise * (float) rng.normal();
        }
    }

    std::vector<int32_t> sample_codes(const std::vector<float> & logits, Rng & rng) const {
        const int n = net.n_codes, K = net.codebook_size;
        std::vector<int32_t> codes(n);
        std::vector<double> draw(n);
        for (int i = 0; i < n; i++) draw[i] = rng.uniform();
        parallel_for(n, [&](int i) {
            std::vector<double> p(K);
            const float * l = logits.data() + (size_t) i * K;
            const float mx = *std::max_element(l, l + K);
            double sum = 0;
            for (int k = 0; k < K; k++) sum += (p[k] = std::exp((double) l[k] - mx));
            const double target = draw[i] * sum;
            double acc = 0;
            int pick = K - 1;
            for (int k = 0; k < K; k++) {
                acc += p[k];
                if (acc >= target) { pick = k; break; }
            }
            codes[i] = pick;
        });
        return codes;
    }

    std::vector<llama_token> t2i_tokens(const std::string & prompt) const {
        std::vector<llama_token> ids(net.t2i_head.begin(), net.t2i_head.end());
        std::vector<llama_token> p = bb.tokenize(prompt);
        if ((int) p.size() > net.max_prompt_tokens) p.resize(net.max_prompt_tokens);
        ids.insert(ids.end(), p.begin(), p.end());
        ids.insert(ids.end(), net.t2i_tail.begin(), net.t2i_tail.end());
        return ids;
    }

    Image decode_codes(const std::vector<int32_t> & codes, const std::string & text, const Image * source = nullptr, int task = 0) {
        const std::vector<float> tg = net.text_guidance(bpe.encode(text));
        if (!source) return to_image(net.decode(codes, tg), 512);
        std::vector<float> src = to_planes(*source);
        for (auto & v : src) v /= 255.0f;
        return to_image(net.decode(codes, tg, &src, task), 512);
    }

    Image text_to_image(const std::string & prompt, uint64_t seed, std::vector<int32_t> * codes_out = nullptr) {
        Rng rng(seed);
        std::vector<float> state;
        int k = 0;
        sample_state(rng, state, k);
        Segment seg;
        seg.tokens = t2i_tokens(prompt);
        const int n = (int) seg.tokens.size();
        seg.pos = Backbone::text_pos(0, n);
        const std::vector<float> din = net.decision_inputs(state, k);
        const std::vector<float> hq = bb.forward({seg}, din, Backbone::text_pos(n, net.n_codes));
        const std::vector<float> logits = net.code_logits(hq, state, k);
        const std::vector<int32_t> codes = sample_codes(logits, rng);
        if (codes_out) *codes_out = codes;
        return decode_codes(codes, prompt);
    }

    std::vector<float> vision_tokens(const Image & im, int & gh, int & gw) {
        if (!vision) fail(info.has_mmproj ? "the Teveration vision tower is not loaded"
                                          : "this Teveration file is text-to-image only (it has no vision tower): image-to-image and dense prediction need Teveration-2.gguf");
        // Qwen3-VL vision tower: patch 16 and 2 x 2 merger, so every 32 input pixels give one token per axis
        const int factor = 32;
        if (im.width % factor != 0 || im.height % factor != 0) fail("Teveration vision input must have sides divisible by 32");
        gh = im.height / factor;
        gw = im.width / factor;
        if (gh * gw > 432) fail("Teveration vision input exceeds the 576 x 768 dense grid");
        mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) im.width, (uint32_t) im.height, im.rgb.data());
        if (!bmp) fail("cannot create the vision bitmap");
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_input_part part = { nullptr, bmp };
        const mtmd_input_part * parts[1] = { &part };
        int rc = mtmd_tokenize_from_parts(vision, chunks, parts, 1, false);
        if (rc != 0) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            fail("the Teveration vision preprocessor failed (" + std::to_string(rc) + ")");
        }
        const mtmd_input_chunk * chunk = nullptr;
        const size_t nchunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < nchunks; ++i) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                chunk = c;
                break;
            }
        }
        if (!chunk) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            fail("the Teveration vision preprocessor produced no image chunk");
        }
        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if ((int) n_tokens != gh * gw) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            fail("the vision preprocessor changed the expected " + std::to_string(gw) + " x " + std::to_string(gh) +
                 " grid to " + std::to_string(n_tokens) + " tokens");
        }
        rc = mtmd_encode_chunk(vision, chunk);
        const float * data = rc == 0 ? mtmd_get_output_embd(vision) : nullptr;
        if (rc != 0 || !data) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            fail("the Teveration vision tower failed (" + std::to_string(rc) + ")");
        }
        std::vector<float> out((size_t) n_tokens * (size_t) net.hidden);
        std::memcpy(out.data(), data, out.size() * sizeof(float));
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        return out;
    }

    std::vector<Segment> image_prefix(const std::vector<float> & vis, int gh, int gw,
                                      const std::vector<llama_token> & instr, int & last_pos) const {
        const int s = (int) net.src_head.size();
        Segment head, img, rest;
        head.tokens.assign(net.src_head.begin(), net.src_head.end());
        head.pos = Backbone::text_pos(0, s);
        img.embd = vis;
        img.pos.resize((size_t) gh * gw * 3);
        for (int r = 0; r < gh; r++) {
            for (int c = 0; c < gw; c++) {
                int32_t * p = &img.pos[(size_t) (r * gw + c) * 3];
                p[0] = s;
                p[1] = s + r;
                p[2] = s + c;
            }
        }
        rest.tokens.assign(net.src_mid.begin(), net.src_mid.end());
        rest.tokens.insert(rest.tokens.end(), instr.begin(), instr.end());
        rest.tokens.insert(rest.tokens.end(), net.src_tail.begin(), net.src_tail.end());
        const int after = s + std::max(gh, gw);
        rest.pos = Backbone::text_pos(after, (int) rest.tokens.size());
        last_pos = after + (int) rest.tokens.size() - 1;
        return {head, img, rest};
    }

    static std::string with_caption(std::string text, const std::string & caption) {
        const size_t p = text.find("{cap}");
        if (p != std::string::npos) text.replace(p, 5, caption);
        return text;
    }

    Image image_to_image(const Image & source_in, const std::string & task, const std::string & caption, uint64_t seed,
                         std::vector<int32_t> * codes_out = nullptr, Image * prepared_out = nullptr) {
        const auto it = std::find(net.i2i_tasks.begin(), net.i2i_tasks.end(), task);
        if (it == net.i2i_tasks.end()) fail("unknown image-to-image task " + task);
        const size_t ti = (size_t) (it - net.i2i_tasks.begin());
        Image source = center_square(source_in, 512);
        if (task == "colorize") source = to_gray(source);
        if (prepared_out) *prepared_out = source;
        Rng rng(seed);
        std::vector<float> state;
        int k = 0;
        sample_state(rng, state, k);
        int gh = 0, gw = 0, last = 0;
        const std::vector<float> vis = vision_tokens(source, gh, gw);
        std::vector<llama_token> instr = bb.tokenize(with_caption(net.i2i_instruction[ti], caption));
        if ((int) instr.size() > net.max_prompt_tokens) instr.resize(net.max_prompt_tokens);
        const std::vector<Segment> prefix = image_prefix(vis, gh, gw, instr, last);
        const std::vector<float> hq = bb.forward(prefix, net.decision_inputs(state, k), Backbone::text_pos(last + 1, net.n_codes));
        const std::vector<float> logits = net.code_logits(hq, state, k);
        const std::vector<int32_t> codes = sample_codes(logits, rng);
        if (codes_out) *codes_out = codes;
        return decode_codes(codes, with_caption(net.i2i_decoder_text[ti], caption), &source, net.i2i_decoder_task[ti]);
    }

    DenseResult dense_predict(const Image & picture) {
        const int H = picture.height, W = picture.width;
        const Image x = resize_bilinear(picture, net.dense_input_hw[1], net.dense_input_hw[0]);
        int gh = 0, gw = 0;
        const std::vector<float> vis = vision_tokens(x, gh, gw);
        const int n = gh * gw, s = (int) net.src_head.size();
        const std::vector<float> queries = net.dense_inputs(vis, n);
        DenseResult res;
        res.width = W;
        res.height = H;
        for (size_t t = 0; t < net.dense_tasks.size(); t++) {
            int last = 0, C = 0;
            const std::vector<Segment> prefix = image_prefix(vis, gh, gw, bb.tokenize(net.dense_instruction[t]), last);
            std::vector<int32_t> pos((size_t) n * 3);
            for (int r = 0; r < gh; r++) {
                for (int c = 0; c < gw; c++) {
                    int32_t * p = &pos[(size_t) (r * gw + c) * 3];
                    p[0] = last + 1;
                    p[1] = s + r;
                    p[2] = s + c;
                }
            }
            const std::vector<float> hq = bb.forward(prefix, queries, pos);
            const std::vector<float> raw = net.dense_readout(net.dense_tasks[t], hq, gh, gw, C);
            const std::vector<float> full = interp(raw, C, gh * net.dense_sub, gw * net.dense_sub, H, W);
            const size_t px = (size_t) H * W;
            if (net.dense_tasks[t] == "seg") {
                res.seg.resize(px);
                for (size_t i = 0; i < px; i++) {
                    int best = 0;
                    for (int c = 1; c < C; c++)
                        if (full[(size_t) c * px + i] > full[(size_t) best * px + i]) best = c;
                    res.seg[i] = (uint8_t) best;
                }
            } else if (net.dense_tasks[t] == "depth") {
                res.depth.resize(px);
                for (size_t i = 0; i < px; i++) res.depth[i] = std::exp(std::min(5.0f, std::max(-5.0f, full[i])));
            } else {
                res.normal.resize(px * 3);
                for (size_t i = 0; i < px; i++) {
                    const float a = full[i], b = full[px + i], c = full[2 * px + i];
                    const float len = std::max(1e-12f, std::sqrt(a * a + b * b + c * c));
                    res.normal[i * 3] = a / len;
                    res.normal[i * 3 + 1] = b / len;
                    res.normal[i * 3 + 2] = c / len;
                }
            }
        }
        return res;
    }
};

} // namespace tev

// ---- single-file metadata ---------------------------------------------------------------------------------------------------
static uint64_t tev_kv_u64(const gguf_context * g, const char * key, bool * present = nullptr) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        if (present) *present = false;
        return 0;
    }
    if (present) *present = true;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT64: return gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:  return (uint64_t) gguf_get_val_i64(g, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return (uint64_t) gguf_get_val_i32(g, id);
        default: return 0;
    }
}

bool tev_is_single_file(const std::string & path, tev_single_info * info) {
    if (path.empty()) return false;
    const std::string saved = gguf_get_part();
    gguf_set_part("");
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    bool single = false;
    if (g) {
        single = gguf_find_key(g, "single.version") >= 0;
        if (single && info) {
            *info = {};
            info->backbone_size = tev_kv_u64(g, "single.backbone.size", &info->has_backbone);
            info->adapter_size  = tev_kv_u64(g, "single.adapter.size",  &info->has_adapter);
            info->image_size    = tev_kv_u64(g, "single.image.size",    &info->has_image);
            info->mmproj_size   = tev_kv_u64(g, "single.mmproj.size",   &info->has_mmproj);
        }
        gguf_free(g);
    }
    gguf_set_part(saved.c_str());
    return single;
}

// ---- C API ------------------------------------------------------------------------------------------------------------------
struct tev_engine {
    tev::Teveration model;
};

tev_engine * tev_engine_load(const tev_engine_params & p, std::string & err) {
    err.clear();
    tev_engine * e = new tev_engine();
    try {
        tev::Options o;
        o.model_path = p.model_path;
        o.shared_model = p.shared_model;
        o.gpu = p.use_gpu;
        o.n_gpu_layers = p.n_gpu_layers;
        o.threads = p.n_threads > 0 ? p.n_threads : 4;
        e->model.load(o);
        return e;
    } catch (const std::exception & ex) {
        err = ex.what();
        delete e;
        return nullptr;
    }
}

void tev_engine_free(tev_engine * e) {
    delete e;
}

bool tev_engine_has_vision(const tev_engine * e) {
    return e && e->model.vision != nullptr;
}

std::string tev_engine_backend_name(const tev_engine * e) {
    return e ? e->model.net.backend_name() : std::string();
}


bool tev_engine_t2i(tev_engine * e, const char * prompt, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, std::string & err) {
    if (!e || !prompt || !out_rgb) {
        err = "null Teveration t2i request";
        return false;
    }
    try {
        std::vector<int32_t> codes;
        const tev::Image im = e->model.text_to_image(prompt, seed, &codes);
        std::memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_codes) std::memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
        return true;
    } catch (const std::exception & ex) {
        err = ex.what();
        return false;
    }
}

bool tev_engine_i2i(tev_engine * e, const char * task, const char * caption,
                    const uint8_t * src_rgb, int w, int h, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, uint8_t * out_prepared_rgb, std::string & err) {
    if (!e || !task || !src_rgb || w <= 0 || h <= 0 || !out_rgb) {
        err = "null Teveration i2i request";
        return false;
    }
    try {
        tev::Image src;
        src.width = w;
        src.height = h;
        src.rgb.assign(src_rgb, src_rgb + (size_t) w * h * 3);
        std::vector<int32_t> codes;
        tev::Image prepared;
        const tev::Image im = e->model.image_to_image(src, task, caption ? caption : "", seed, &codes, &prepared);
        std::memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_prepared_rgb) std::memcpy(out_prepared_rgb, prepared.rgb.data(), prepared.rgb.size());
        if (out_codes) std::memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
        return true;
    } catch (const std::exception & ex) {
        err = ex.what();
        return false;
    }
}

bool tev_engine_dense(tev_engine * e, const uint8_t * rgb, int w, int h,
                      tev_dense_result & out, std::string & err) {
    if (!e || !rgb || w <= 0 || h <= 0) {
        err = "null Teveration dense request";
        return false;
    }
    try {
        tev::Image pic;
        pic.width = w;
        pic.height = h;
        pic.rgb.assign(rgb, rgb + (size_t) w * h * 3);
        const tev::DenseResult r = e->model.dense_predict(pic);
        out.width = r.width;
        out.height = r.height;
        out.seg = r.seg;
        out.depth = r.depth;
        out.normal = r.normal;
        out.classes = e->model.net.dense_classes;
        return true;
    } catch (const std::exception & ex) {
        err = ex.what();
        return false;
    }
}
