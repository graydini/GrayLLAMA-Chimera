// Native system-one SVG generator head (prototype memory) - see svg_head.h.

#include "svg/svg_head.h"

#include "common.h"
#include "base64.hpp"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <cctype>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

struct svg_runtime {
    std::mutex mutex;
    std::string head_path;
    std::string model_name;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    int vocab_width = 0;
    int input_dim = 0;
    int proj_dim = 0;
    int n_proto = 0;
    int n_domains = 0;
    std::map<std::string, std::vector<float>> tensors;
    std::vector<int8_t> svg_blob;
    std::vector<double> svg_offs;
    float domain_weight = 1.0f;
    float raw_weight = 0.0f;
    float lex_weight = 0.0f;
    std::vector<int8_t> name_blob;
    std::vector<double> name_offs;
    std::vector<std::vector<std::string>> proto_tokens;
    std::unordered_set<std::string> vocab;
};

std::vector<std::string> svg_tokenize_name(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            cur.push_back((char) std::tolower(c));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

svg_runtime & svg_rt() {
    static svg_runtime r;
    return r;
}

svg_runtime & svg_image_rt() {
    static svg_runtime r;
    return r;
}

std::string svg_home_path(const std::string & rel) {
    const char * home = std::getenv("HOME");
    if (home && *home) {
        return (std::filesystem::path(home) / rel).string();
    }
    return rel;
}

std::string svg_head_path() {
    const char * v = std::getenv("SVG_HEAD");
    if (v && *v) return std::string(v);
    return svg_home_path("jeveration-gguf/svg-head.gguf");
}

std::string svg_image_head_path() {
    const char * v = std::getenv("SVG_IMAGE_HEAD");
    if (v && *v) return std::string(v);
    const std::string p = svg_home_path("jeveration-gguf/svg-head-image.gguf");
    if (std::filesystem::exists(p)) return p;
    return svg_head_path();
}

void svg_free_locked(svg_runtime & r) {
    if (r.batch) llama_batch_ext_free(r.batch);
    if (r.ctx) llama_free(r.ctx);
    r.batch = nullptr;
    r.ctx = nullptr;
    r.model = nullptr;
    r.tensors.clear();
    r.svg_blob.clear();
    r.svg_offs.clear();
    r.name_blob.clear();
    r.name_offs.clear();
    r.proto_tokens.clear();
    r.vocab.clear();
    r.model_name.clear();
}

bool svg_read_gguf(const std::string & path, svg_runtime & r, std::string & err) {
    ggml_context * wctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ false, /*ctx*/ &wctx };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        err = "cannot load SVG head GGUF " + path;
        return false;
    }
    auto get_u32 = [&](const char * key, int def) -> int {
        int id = gguf_find_key(gctx, key);
        if (id < 0) return def;
        return (int) gguf_get_val_u32(gctx, id);
    };
    auto get_f32 = [&](const char * key, float def) -> float {
        int id = gguf_find_key(gctx, key);
        if (id < 0) return def;
        return gguf_get_val_f32(gctx, id);
    };
    const int mode = get_u32("svg.head_mode", 0);
    r.domain_weight = get_f32("svg.domain_weight", 1.0f);
    r.raw_weight = get_f32("svg.raw_weight", 0.0f);
    r.lex_weight = get_f32("svg.lex_weight", 0.0f);
    r.input_dim = get_u32("svg.input_dim", 0);
    r.proj_dim  = get_u32("svg.proj_dim", 0);
    r.n_proto   = get_u32("svg.n_proto", 0);
    r.n_domains = get_u32("svg.n_domains", 0);
    if (mode != 2) {
        err = "SVG head GGUF is not a prototype-memory head (head_mode=" +
              std::to_string(mode) + ")";
        gguf_free(gctx);
        ggml_free(wctx);
        return false;
    }
    if (r.input_dim <= 0 || r.proj_dim <= 0 || r.n_proto <= 0 || r.n_domains <= 0) {
        err = "SVG head GGUF metadata is incomplete";
        gguf_free(gctx);
        ggml_free(wctx);
        return false;
    }
    const int n_tensors = gguf_get_n_tensors(gctx);
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(wctx, name);
        if (!t) {
            err = std::string("SVG head tensor missing in context: ") + name;
            gguf_free(gctx);
            ggml_free(wctx);
            return false;
        }
        const size_t n = (size_t) ggml_nelements(t);
        if (std::string(name) == "proto_svg") {
            if (t->type != GGML_TYPE_I8) {
                err = "SVG head proto_svg tensor is not I8";
                gguf_free(gctx);
                ggml_free(wctx);
                return false;
            }
            r.svg_blob.assign((const int8_t *) t->data, (const int8_t *) t->data + n);
            continue;
        }
        if (std::string(name) == "proto_svg_off") {
            if (t->type != GGML_TYPE_F64) {
                err = "SVG head proto_svg_off tensor is not F64";
                gguf_free(gctx);
                ggml_free(wctx);
                return false;
            }
            r.svg_offs.assign((const double *) t->data, (const double *) t->data + n);
            continue;
        }
        if (std::string(name) == "proto_names") {
            if (t->type != GGML_TYPE_I8) {
                err = "SVG head proto_names tensor is not I8";
                gguf_free(gctx);
                ggml_free(wctx);
                return false;
            }
            r.name_blob.assign((const int8_t *) t->data, (const int8_t *) t->data + n);
            continue;
        }
        if (std::string(name) == "proto_names_off") {
            if (t->type != GGML_TYPE_F64) {
                err = "SVG head proto_names_off tensor is not F64";
                gguf_free(gctx);
                ggml_free(wctx);
                return false;
            }
            r.name_offs.assign((const double *) t->data, (const double *) t->data + n);
            continue;
        }
        if (t->type != GGML_TYPE_F32) {
            err = std::string("SVG head tensor is not F32: ") + name;
            gguf_free(gctx);
            ggml_free(wctx);
            return false;
        }
        std::vector<float> v(n);
        std::memcpy(v.data(), t->data, n * sizeof(float));
        r.tensors[name] = std::move(v);
    }
    gguf_free(gctx);
    ggml_free(wctx);
    auto need = [&](const char * name, size_t count) -> bool {
        auto it = r.tensors.find(name);
        if (it == r.tensors.end() || it->second.size() != count) {
            err = std::string("SVG head tensor missing or wrong size: ") + name;
            return false;
        }
        return true;
    };
    const size_t D = (size_t) r.input_dim;
    const size_t P = (size_t) r.proj_dim;
    const size_t K = (size_t) r.n_proto;
    const size_t C = (size_t) r.n_domains;
    if (!need("in_mean", D) || !need("in_std", D) ||
        !need("proj.weight", P * D) ||
        !need("dom.weight", C * D) || !need("dom.bias", C) ||
        !need("proto_emb", K * P) || !need("proto_dom", K * C) ||
        r.svg_offs.size() != K + 1 || r.svg_blob.empty()) {
        r.tensors.clear();
        r.svg_blob.clear();
        r.svg_offs.clear();
        return false;
    }
    if (r.raw_weight > 0.0f) {
        if (!need("proto_raw", K * D)) {
            r.tensors.clear();
            r.svg_blob.clear();
            r.svg_offs.clear();
            return false;
        }
    } else {
        r.raw_weight = 0.0f;
    }
    if (r.lex_weight > 0.0f) {
        if (r.name_offs.size() != K + 1 || r.name_blob.empty()) {
            err = "SVG head lexical tensors are missing";
            r.tensors.clear();
            r.svg_blob.clear();
            r.svg_offs.clear();
            return false;
        }
        r.proto_tokens.assign((size_t) K, {});
        r.vocab.clear();
        for (size_t k = 0; k < K; ++k) {
            const int64_t b = (int64_t) r.name_offs[k];
            const int64_t e = (int64_t) r.name_offs[k + 1];
            if (b < 0 || e < b || e > (int64_t) r.name_blob.size()) {
                err = "SVG head proto name offset is outside the blob";
                r.tensors.clear();
                r.svg_blob.clear();
                r.svg_offs.clear();
                return false;
            }
            std::string nm((const char *) r.name_blob.data() + b, (size_t) (e - b));
            auto toks = svg_tokenize_name(nm);
            std::sort(toks.begin(), toks.end());
            toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
            for (const auto & t : toks) r.vocab.insert(t);
            r.proto_tokens[k] = std::move(toks);
        }
    } else {
        r.lex_weight = 0.0f;
    }
    return true;
}

const std::vector<float> * svg_tensor(const svg_runtime & r, const std::string & name) {
    auto it = r.tensors.find(name);
    return it == r.tensors.end() ? nullptr : &it->second;
}

bool svg_ensure_locked(svg_runtime & r, const common_params & params, llama_model * model,
                       const std::string & model_name, bool image, std::string & err) {
    const std::string path = image ? svg_image_head_path() : svg_head_path();
    if (r.ctx && r.model == model && r.head_path == path && r.model_name == model_name) {
        return true;
    }
    svg_free_locked(r);
    r.head_path = path;
    if (!model) {
        err = "llama-server has no loaded backbone for the SVG head";
        return false;
    }
    if (!svg_read_gguf(path, r, err)) {
        return false;
    }
    const int width = llama_model_n_embd(model);
    r.vocab_width = width;
    if (width != r.input_dim) {
        err = "SVG head expects backbone hidden width " + std::to_string(r.input_dim) +
              ", but the loaded backbone '" + model_name + "' has width " + std::to_string(width);
        r.tensors.clear();
        return false;
    }
    llama_context_params lcp = llama_context_default_params();
    lcp.n_ctx = 512;
    lcp.n_batch = 512;
    lcp.n_ubatch = 512;
    lcp.n_seq_max = 1;
    lcp.n_threads = std::max(1, params.cpuparams.n_threads);
    lcp.n_threads_batch = std::max(1, params.cpuparams.n_threads);
    lcp.embeddings = true;
    lcp.embeddings_only = true;
    lcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    r.ctx = llama_init_from_model(model, lcp);
    if (!r.ctx) {
        err = "cannot create embeddings context for the SVG head";
        r.tensors.clear();
        return false;
    }
    r.batch = llama_batch_ext_init(r.ctx);
    if (!r.batch) {
        err = "cannot create batch for the SVG head";
        svg_free_locked(r);
        return false;
    }
    r.model = model;
    r.model_name = model_name;
    fprintf(stderr, "[svg] prototype head ready on backbone '%s' (width %d, proto %d)\n",
            model_name.c_str(), width, r.n_proto);
    return true;
}

std::string svg_head_from_mean(svg_runtime & r, const std::vector<float> & mean,
                               const std::string & query,
                               std::chrono::steady_clock::time_point t0,
                               double & seconds, std::string & err) {
    const int D = r.vocab_width;
    const int P = r.proj_dim;
    if ((int) mean.size() != D) {
        err = "backbone hidden width mismatch";
        return {};
    }
    const auto & in_mean = *svg_tensor(r, "in_mean");
    const auto & in_std = *svg_tensor(r, "in_std");
    std::vector<float> x((size_t) D, 0.0f);
    for (int d = 0; d < D; ++d) x[d] = (mean[d] - in_mean[d]) / in_std[d];

    const auto & domW = *svg_tensor(r, "dom.weight");
    const auto & domB = *svg_tensor(r, "dom.bias");
    const int C = r.n_domains;
    std::vector<float> dom_logits((size_t) C, 0.0f);
    float dom_max = -1e30f;
    for (int c = 0; c < C; ++c) {
        const float * row = domW.data() + (size_t) c * D;
        float acc = domB[c];
        for (int d = 0; d < D; ++d) acc += row[d] * x[d];
        dom_logits[c] = acc;
        if (acc > dom_max) dom_max = acc;
    }
    std::vector<float> dom_probs((size_t) C, 0.0f);
    float dom_sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        dom_probs[c] = std::exp(dom_logits[c] - dom_max);
        dom_sum += dom_probs[c];
    }
    for (int c = 0; c < C; ++c) dom_probs[c] /= dom_sum;

    const auto & projW = *svg_tensor(r, "proj.weight");
    const std::vector<float> * projB = svg_tensor(r, "proj.bias");
    std::vector<float> q((size_t) P, 0.0f);
    float qnorm = 0.0f;
    for (int o = 0; o < P; ++o) {
        const float * row = projW.data() + (size_t) o * D;
        float acc = projB ? (*projB)[o] : 0.0f;
        for (int d = 0; d < D; ++d) acc += row[d] * x[d];
        q[o] = acc;
        qnorm += acc * acc;
    }
    qnorm = std::sqrt(qnorm) + 1e-9f;
    for (int o = 0; o < P; ++o) q[o] /= qnorm;

    const auto & proto_emb = *svg_tensor(r, "proto_emb");
    const auto & proto_dom = *svg_tensor(r, "proto_dom");
    const int K = r.n_proto;
    const std::vector<float> * proto_raw = r.raw_weight > 0.0f ? svg_tensor(r, "proto_raw") : nullptr;
    std::vector<float> qx;
    if (proto_raw) {
        qx = x;
        float nx = 0.0f;
        for (int d = 0; d < D; ++d) nx += qx[d] * qx[d];
        nx = std::sqrt(nx) + 1e-9f;
        for (int d = 0; d < D; ++d) qx[d] /= nx;
    }
    std::vector<std::string> qtok;
    if (r.lex_weight > 0.0f && !query.empty()) {
        static const std::unordered_set<std::string> boiler = {"create", "an", "svg", "of"};
        auto toks = svg_tokenize_name(query);
        std::unordered_set<std::string> seen;
        for (const auto & t : toks) {
            if (boiler.count(t) || !r.vocab.count(t) || seen.count(t)) continue;
            seen.insert(t);
            qtok.push_back(t);
        }
        std::sort(qtok.begin(), qtok.end());
    }
    int best = 0;
    float best_score = -1e30f;
    for (int k = 0; k < K; ++k) {
        const float * pe = proto_emb.data() + (size_t) k * P;
        float sim = 0.0f;
        for (int o = 0; o < P; ++o) sim += q[o] * pe[o];
        const float * pd = proto_dom.data() + (size_t) k * C;
        float ds = 0.0f;
        for (int c = 0; c < C; ++c) ds += dom_probs[c] * pd[c];
        float score = sim + r.domain_weight * ds;
        if (proto_raw) {
            const float * pr = proto_raw->data() + (size_t) k * D;
            float rsim = 0.0f;
            for (int d = 0; d < D; ++d) rsim += qx[d] * pr[d];
            score += r.raw_weight * rsim;
        }
        if (!qtok.empty() && r.lex_weight > 0.0f) {
            const auto & pt = r.proto_tokens[(size_t) k];
            int inter = 0;
            for (const auto & t : qtok) {
                if (std::binary_search(pt.begin(), pt.end(), t)) ++inter;
            }
            const float denom = (float) (qtok.size() + pt.size() - inter);
            score += r.lex_weight * ((denom > 0.0f) ? (float) inter / denom : 0.0f);
        }
        if (score > best_score) {
            best_score = score;
            best = k;
        }
    }
    const auto & offs = r.svg_offs;
    const int64_t begin = (int64_t) offs[(size_t) best];
    const int64_t end = (int64_t) offs[(size_t) best + 1];
    if (begin < 0 || end < begin || end > (int64_t) r.svg_blob.size()) {
        err = "SVG prototype offset is outside the blob";
        return {};
    }
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return std::string((const char *) r.svg_blob.data() + begin, (size_t) (end - begin));
}

} // namespace

std::string svg_generator_generate(const common_params & params,
                                   llama_model * model,
                                   const std::string & model_name,
                                   const std::string & prompt,
                                   double & seconds,
                                   std::string & err) {
    auto & r = svg_rt();
    std::lock_guard<std::mutex> lock(r.mutex);
    const auto t0 = std::chrono::steady_clock::now();
    if (!svg_ensure_locked(r, params, model, model_name, false, err)) {
        return {};
    }
    if (prompt.empty()) {
        err = "prompt is empty";
        return {};
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
    if (n < 0) n = -n;
    std::vector<llama_token> toks((size_t) n + 8);
    n = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n <= 0) {
        err = "tokenize failed for the SVG prompt";
        return {};
    }
    toks.resize((size_t) n);
    if (n > 512) {
        toks.resize(512);
        n = 512;
    }
    llama_memory_clear(llama_get_memory(r.ctx), true);
    llama_batch_ext_clear(r.batch);
    llama_set_causal_attn(r.ctx, true);
    for (int i = 0; i < n; ++i) {
        int32_t idx = llama_batch_ext_add_token(r.batch, 0, toks[i]);
        if (idx < 0) {
            err = "SVG prompt batch add failed";
            return {};
        }
        llama_pos pos = (llama_pos) i;
        if (!llama_batch_ext_set_pos(r.batch, idx, &pos) ||
            !llama_batch_ext_set_output_embd(r.batch, idx, true)) {
            err = "SVG prompt batch pos/embd failed";
            return {};
        }
    }
    int rc = llama_process(r.ctx, LLAMA_PROCESS_TYPE_DECODE, r.batch);
    if (rc != 0) {
        err = "backbone prompt pass failed (" + std::to_string(rc) + ")";
        return {};
    }
    const int D = r.vocab_width;
    std::vector<float> mean((size_t) D, 0.0f);
    for (int t = 0; t < n; ++t) {
        const float * row = llama_get_embeddings_ith(r.ctx, t);
        if (!row) {
            err = "backbone hidden row " + std::to_string(t) + " missing";
            return {};
        }
        for (int d = 0; d < D; ++d) mean[d] += row[d];
    }
    for (int d = 0; d < D; ++d) mean[d] /= (float) n;
    return svg_head_from_mean(r, mean, prompt, t0, seconds, err);
}

std::string svg_generator_generate_image(const common_params & params,
                                         llama_model * model,
                                         const std::string & model_name,
                                         mtmd_context * mctx,
                                         const std::string & marker,
                                         const std::string & image_b64,
                                         double & seconds,
                                         std::string & err) {
    auto & r = svg_image_rt();
    std::lock_guard<std::mutex> lock(r.mutex);
    const auto t0 = std::chrono::steady_clock::now();
    if (!svg_ensure_locked(r, params, model, model_name, true, err)) {
        return {};
    }
    if (!mctx) {
        err = "the vision projector (mmproj) is not loaded; start llama-server with --mmproj";
        return {};
    }
    if (image_b64.empty()) {
        err = "image is empty";
        return {};
    }
    std::string b64 = image_b64;
    const size_t comma = b64.find(',');
    if (comma != std::string::npos) b64 = b64.substr(comma + 1);
    std::string raw;
    try {
        raw = base64::decode(b64);
    } catch (const std::exception &) {
        err = "cannot decode the image base64";
        return {};
    }
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_buf(
            mctx, (const unsigned char *) raw.data(), raw.size(), false, opt);
    if (!wrap.bitmap) {
        err = "cannot decode the image";
        return {};
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (marker.empty()) {
        err = "the vision media marker is empty";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(wrap.bitmap);
        return {};
    }
    mtmd_input_text inp = { marker.c_str(), marker.size(), true, true };
    const mtmd_bitmap * bptr[1] = { wrap.bitmap };
    const int32_t tok_rc = mtmd_tokenize(mctx, chunks, &inp, bptr, 1);
    if (tok_rc != 0) {
        err = "cannot tokenize the image";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(wrap.bitmap);
        return {};
    }
    const size_t n_chunk_tokens = mtmd_helper_get_n_tokens(chunks);
    const llama_pos n_chunk_pos = mtmd_helper_get_n_pos(chunks);
    if (n_chunk_tokens > 512 || n_chunk_pos > 512) {
        err = "image needs " + std::to_string(n_chunk_tokens) +
              " tokens; resize it to at most 448 pixels on the long side";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(wrap.bitmap);
        return {};
    }
    const int D = r.vocab_width;
    const int img_dim = llama_model_n_embd_inp(model);
    std::vector<float> mean((size_t) D, 0.0f);
    int n_rows = 0;
    llama_pos n_past = 0;
    bool ok = true;
    llama_memory_clear(llama_get_memory(r.ctx), true);
    llama_set_causal_attn(r.ctx, true);
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t ci = 0; ci < n_chunks && ok; ++ci) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, ci);
        const auto type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &nt);
            size_t off = 0;
            while (off < nt && ok) {
                const int cnt = (int) std::min<size_t>(nt - off, 512);
                llama_batch_ext_clear(r.batch);
                for (int i = 0; i < cnt; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(r.batch, 0, toks[off + i]);
                    if (idx < 0) { err = "vision text batch add failed"; ok = false; break; }
                    llama_pos pos = n_past + i;
                    if (!llama_batch_ext_set_pos(r.batch, idx, &pos) ||
                        !llama_batch_ext_set_output_embd(r.batch, idx, true)) {
                        err = "vision text batch pos/embd failed"; ok = false; break;
                    }
                }
                if (!ok) break;
                if (llama_process(r.ctx, LLAMA_PROCESS_TYPE_DECODE, r.batch) != 0) {
                    err = "vision text pass failed"; ok = false; break;
                }
                for (int i = 0; i < cnt; ++i) {
                    const float * row = llama_get_embeddings_ith(r.ctx, i);
                    if (!row) { err = "vision text hidden row missing"; ok = false; break; }
                    for (int d = 0; d < D; ++d) mean[d] = row[d];
                    ++n_rows;
                }
                n_past += cnt;
                off += (size_t) cnt;
            }
        } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            if (mtmd_encode_chunk(mctx, chunk) != 0) {
                err = "vision encoder failed";
                ok = false;
                break;
            }
            float * embd = mtmd_get_output_embd(mctx);
            const int n_tokens = (int) mtmd_input_chunk_get_n_tokens(chunk);
            const mtmd_image_tokens * image = mtmd_input_chunk_get_tokens_image(chunk);
            if (!embd || !image || n_tokens <= 0) {
                err = "vision encoder returned no embeddings";
                ok = false;
                break;
            }
            const bool mrope = mtmd_decode_use_mrope(mctx);
            const int n_pos_per = mrope ? 4 : 1;
            std::vector<llama_pos> pos((size_t) n_tokens * (size_t) n_pos_per, 0);
            for (int i = 0; i < n_tokens; ++i) {
                if (mrope) {
                    const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, n_past, (size_t) i);
                    pos[(size_t) i] = rel.t;
                    pos[(size_t) n_tokens + (size_t) i] = rel.y;
                    pos[(size_t) 2 * n_tokens + (size_t) i] = rel.x;
                    pos[(size_t) 3 * n_tokens + (size_t) i] = rel.z;
                } else {
                    pos[(size_t) i] = n_past + i;
                }
            }
            const bool non_causal = mtmd_decode_use_non_causal(mctx, chunk);
            if (non_causal) llama_set_causal_attn(r.ctx, false);
            for (int off = 0; off < n_tokens && ok; off += 512) {
                const int cnt = std::min(512, n_tokens - off);
                llama_batch_ext_clear(r.batch);
                for (int i = 0; i < cnt; ++i) {
                    const int gi = off + i;
                    const llama_embd e = { embd + (size_t) gi * (size_t) img_dim, 1, (size_t) img_dim };
                    const int32_t idx = llama_batch_ext_add_embd(r.batch, 0, e);
                    if (idx < 0) { err = "vision image batch add failed"; ok = false; break; }
                    llama_pos p[4] = { 0, 0, 0, 0 };
                    for (int j = 0; j < n_pos_per; ++j) p[j] = pos[(size_t) j * (size_t) n_tokens + (size_t) gi];
                    if (!llama_batch_ext_set_pos(r.batch, idx, p) ||
                        !llama_batch_ext_set_output_embd(r.batch, idx, true)) {
                        err = "vision image batch pos/embd failed"; ok = false; break;
                    }
                }
                if (!ok) break;
                if (llama_process(r.ctx, LLAMA_PROCESS_TYPE_DECODE, r.batch) != 0) {
                    err = "vision image pass failed"; ok = false; break;
                }
                for (int i = 0; i < cnt; ++i) {
                    const float * row = llama_get_embeddings_ith(r.ctx, i);
                    if (!row) { err = "vision image hidden row missing"; ok = false; break; }
                    for (int d = 0; d < D; ++d) mean[d] = row[d];
                    ++n_rows;
                }
            }
            if (non_causal) llama_set_causal_attn(r.ctx, true);
            n_past += mtmd_input_chunk_get_n_pos(chunk);
        } else {
            err = "unsupported media chunk for the SVG head";
            ok = false;
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(wrap.bitmap);
    if (!ok) return {};
    if (n_rows <= 0) {
        err = "vision pass returned no hidden rows";
        return {};
    }
    return svg_head_from_mean(r, mean, std::string(), t0, seconds, err);
}

void svg_generator_shutdown() {
    {
        auto & r = svg_rt();
        std::lock_guard<std::mutex> lock(r.mutex);
        svg_free_locked(r);
    }
    {
        auto & r = svg_image_rt();
        std::lock_guard<std::mutex> lock(r.mutex);
        svg_free_locked(r);
    }
}
