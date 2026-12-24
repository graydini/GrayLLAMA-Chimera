// Native system-one three.js scene head v2 (prototype memory) - see scene_head.h
// and tools/threejs/schema.md.

#include "threejs/scene_head.h"

#include "common.h"
#include "base64.hpp"
#include "ggml.h"
#include "gguf.h"
#include <nlohmann/json.hpp>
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
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct threejs_runtime {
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
    int n_objects = 0;
    int n_shape = 0;
    int obj_dim = 0;
    int scene_dim = 0;
    int target_dim = 0;
    std::map<std::string, std::vector<float>> tensors;
    int topk = 1;
    int rand_dim = 0;
    float rand_weight = 0.0f;
};

threejs_runtime & rt() {
    static threejs_runtime r;
    return r;
}

threejs_runtime & image_rt() {
    static threejs_runtime r;
    return r;
}

std::string tj_home_path(const std::string & rel) {
    const char * home = std::getenv("HOME");
    if (home && *home) {
        return (std::filesystem::path(home) / rel).string();
    }
    return rel;
}

std::string tj_head_path() {
    const char * v = std::getenv("THREEJS_HEAD");
    if (v && *v) return std::string(v);
    return tj_home_path("jeveration-gguf/threejs-head.gguf");
}

std::string tj_image_head_path() {
    const char * v = std::getenv("THREEJS_IMAGE_HEAD");
    if (v && *v) return std::string(v);
    const std::string p = tj_home_path("jeveration-gguf/threejs-head-image.gguf");
    if (std::filesystem::exists(p)) return p;
    return tj_head_path();
}

void tj_free_locked(threejs_runtime & r) {
    if (r.batch) llama_batch_ext_free(r.batch);
    if (r.ctx) llama_free(r.ctx);
    r.batch = nullptr;
    r.ctx = nullptr;
    r.model = nullptr;
    r.tensors.clear();
    r.model_name.clear();
}

bool tj_read_gguf(const std::string & path, threejs_runtime & r, std::string & err) {
    ggml_context * wctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ false, /*ctx*/ &wctx };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        err = "cannot load three.js scene head GGUF " + path;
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
    const int mode = get_u32("threejs.head_mode", 0);
    r.topk       = get_u32("threejs.topk", 1);
    r.rand_dim   = get_u32("threejs.rand_dim", 0);
    r.rand_weight = get_f32("threejs.rand_weight", 0.0f);
    r.input_dim  = get_u32("threejs.input_dim", 0);
    r.proj_dim   = get_u32("threejs.proj_dim", 0);
    r.n_proto    = get_u32("threejs.n_proto", 0);
    r.n_domains  = get_u32("threejs.n_domains", 0);
    r.n_objects  = get_u32("threejs.n_objects", 12);
    r.n_shape    = get_u32("threejs.n_shape", 8);
    r.obj_dim    = get_u32("threejs.obj_dim", 23);
    r.scene_dim  = get_u32("threejs.scene_dim", 21);
    r.target_dim = get_u32("threejs.target_dim", 297);
    if (mode != 2) {
        err = "three.js scene head GGUF is not a prototype-memory v2 head (head_mode=" +
              std::to_string(mode) + ")";
        gguf_free(gctx);
        ggml_free(wctx);
        return false;
    }
    if (r.input_dim <= 0 || r.proj_dim <= 0 || r.n_proto <= 0 || r.n_domains <= 0 ||
        r.n_objects <= 0 || r.n_shape <= 0 || r.obj_dim <= 0 || r.target_dim <= 0) {
        err = "three.js scene head GGUF metadata is incomplete";
        gguf_free(gctx);
        ggml_free(wctx);
        return false;
    }
    const int n_tensors = gguf_get_n_tensors(gctx);
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(wctx, name);
        if (!t) {
            err = std::string("three.js scene head tensor missing in context: ") + name;
            gguf_free(gctx);
            ggml_free(wctx);
            return false;
        }
        if (t->type != GGML_TYPE_F32) {
            err = std::string("three.js scene head tensor is not F32: ") + name;
            gguf_free(gctx);
            ggml_free(wctx);
            return false;
        }
        const size_t n = (size_t) ggml_nelements(t);
        std::vector<float> v(n);
        std::memcpy(v.data(), t->data, n * sizeof(float));
        r.tensors[name] = std::move(v);
    }
    gguf_free(gctx);
    ggml_free(wctx);
    auto need = [&](const char * name, size_t count) -> bool {
        auto it = r.tensors.find(name);
        if (it == r.tensors.end() || it->second.size() != count) {
            err = std::string("three.js scene head tensor missing or wrong size: ") + name;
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
        !need("proto_scene", K * (size_t) r.target_dim)) {
        r.tensors.clear();
        return false;
    }
    if (r.rand_dim > 0 && r.rand_weight > 0.0f) {
        if (!need("rand.weight", (size_t) r.rand_dim * D) ||
            !need("rand_proto_emb", K * (size_t) r.rand_dim)) {
            r.tensors.clear();
            return false;
        }
    } else {
        r.rand_dim = 0;
        r.rand_weight = 0.0f;
    }
    if (r.topk < 1) r.topk = 1;
    if (r.topk > r.n_proto) r.topk = r.n_proto;
    return true;
}

const std::vector<float> * tj_tensor(const threejs_runtime & r, const std::string & name) {
    auto it = r.tensors.find(name);
    return it == r.tensors.end() ? nullptr : &it->second;
}

bool tj_ensure_locked(threejs_runtime & r, const common_params & params, llama_model * model,
                      const std::string & model_name, bool image, std::string & err) {
    const std::string path = image ? tj_image_head_path() : tj_head_path();
    if (r.ctx && r.model == model && r.head_path == path && r.model_name == model_name) {
        return true;
    }
    tj_free_locked(r);
    r.head_path = path;
    if (!model) {
        err = "llama-server has no loaded backbone for the three.js scene head";
        return false;
    }
    if (!tj_read_gguf(path, r, err)) {
        return false;
    }
    const int width = llama_model_n_embd(model);
    r.vocab_width = width;
    if (width != r.input_dim) {
        err = "three.js scene head expects backbone hidden width " + std::to_string(r.input_dim) +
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
        err = "cannot create embeddings context for the three.js scene head";
        r.tensors.clear();
        return false;
    }
    r.batch = llama_batch_ext_init(r.ctx);
    if (!r.batch) {
        err = "cannot create batch for the three.js scene head";
        tj_free_locked(r);
        return false;
    }
    r.model = model;
    r.model_name = model_name;
    fprintf(stderr, "[threejs] scene prototype head ready on backbone '%s' (width %d, proto %d, domains %d)\n",
            model_name.c_str(), width, r.n_proto, r.n_domains);
    return true;
}

std::string tj_fields_from_scene(const threejs_runtime & r, const float * scene) {
    static const char * const SHAPES[] = {
        "box", "cylinder", "cone", "sphere", "torus", "polyhedron", "flat", "other"
    };
    nlohmann::json objects = nlohmann::json::array();
    const int ob_cont = r.obj_dim - 1 - r.n_shape; // 14
    for (int i = 0; i < r.n_objects; ++i) {
        const float * s = scene + (size_t) i * r.obj_dim;
        if (s[0] < 0.5f) continue;
        int tbest = 0;
        float best = s[1];
        for (int k = 1; k < r.n_shape; ++k) {
            const float v = s[1 + k];
            if (v > best) {
                best = v;
                tbest = k;
            }
        }
        const float * o = s + 1 + r.n_shape;
        nlohmann::json obj;
        obj["type"] = SHAPES[tbest < r.n_shape ? tbest : 0];
        obj["position"] = { o[0], o[1], o[2] };
        obj["size"] = { std::max(o[3], 0.001f), std::max(o[4], 0.001f), std::max(o[5], 0.001f) };
        obj["rotation"] = { o[6], o[7], o[8] };
        obj["color"] = { std::clamp(o[9], 0.0f, 1.0f), std::clamp(o[10], 0.0f, 1.0f), std::clamp(o[11], 0.0f, 1.0f) };
        obj["metalness"] = std::clamp(o[12], 0.0f, 1.0f);
        obj["roughness"] = std::clamp(o[13], 0.0f, 1.0f);
        objects.push_back(obj);
    }
    (void) ob_cont;
    const float * sc = scene + (size_t) r.n_objects * r.obj_dim;
    const float az = sc[3];
    nlohmann::json fields;
    fields["objects"] = objects;
    fields["background"] = {
        std::clamp(sc[0], 0.0f, 1.0f), std::clamp(sc[1], 0.0f, 1.0f), std::clamp(sc[2], 0.0f, 1.0f)
    };
    fields["camera"] = {
        {"azimuth", az}, {"elevation", sc[4]}, {"distance", std::max(sc[5], 0.05f)}, {"fov", sc[6]},
        {"target", { sc[7], sc[8], sc[9] }},
    };
    fields["lights"] = {
        {"directional", {
            {"direction", { sc[10], sc[11], sc[12] }},
            {"color", { std::clamp(sc[13], 0.0f, 1.0f), std::clamp(sc[14], 0.0f, 1.0f), std::clamp(sc[15], 0.0f, 1.0f) }},
            {"intensity", sc[16]},
        }},
        {"ambient", {
            {"color", { std::clamp(sc[17], 0.0f, 1.0f), std::clamp(sc[18], 0.0f, 1.0f), std::clamp(sc[19], 0.0f, 1.0f) }},
            {"intensity", sc[20]},
        }},
    };
    return fields.dump();
}

std::string tj_head_from_mean(threejs_runtime & r, const std::vector<float> & mean,
                              std::chrono::steady_clock::time_point t0,
                              double & seconds, std::string & err) {
    const int D = r.vocab_width;
    const int P = r.proj_dim;
    if ((int) mean.size() != D) {
        err = "backbone hidden width mismatch";
        return {};
    }
    const auto & in_mean = *tj_tensor(r, "in_mean");
    const auto & in_std = *tj_tensor(r, "in_std");
    std::vector<float> x((size_t) D, 0.0f);
    for (int d = 0; d < D; ++d) x[d] = (mean[d] - in_mean[d]) / in_std[d];

    const auto & domW = *tj_tensor(r, "dom.weight");
    const auto & domB = *tj_tensor(r, "dom.bias");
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

    const auto & projW = *tj_tensor(r, "proj.weight");
    const std::vector<float> * projB = tj_tensor(r, "proj.bias");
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

    const auto & proto_emb = *tj_tensor(r, "proto_emb");
    const auto & proto_dom = *tj_tensor(r, "proto_dom");
    const auto & proto_scene = *tj_tensor(r, "proto_scene");
    const int K = r.n_proto;
    std::vector<float> qr;
    if (r.rand_dim > 0 && r.rand_weight > 0.0f) {
        const auto & randW = *tj_tensor(r, "rand.weight");
        const int PR = r.rand_dim;
        qr.assign((size_t) PR, 0.0f);
        float qrn = 0.0f;
        for (int o = 0; o < PR; ++o) {
            const float * row = randW.data() + (size_t) o * D;
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += row[d] * x[d];
            qr[o] = acc;
            qrn += acc * acc;
        }
        qrn = std::sqrt(qrn) + 1e-9f;
        for (int o = 0; o < PR; ++o) qr[o] /= qrn;
    }
    const std::vector<float> * rand_proto = r.rand_dim > 0 && r.rand_weight > 0.0f
        ? tj_tensor(r, "rand_proto_emb") : nullptr;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) r.topk + 1);
    for (int k = 0; k < K; ++k) {
        const float * pe = proto_emb.data() + (size_t) k * P;
        float sim = 0.0f;
        for (int o = 0; o < P; ++o) sim += q[o] * pe[o];
        const float * pd = proto_dom.data() + (size_t) k * C;
        float ds = 0.0f;
        for (int c = 0; c < C; ++c) ds += dom_probs[c] * pd[c];
        float score = sim + ds;
        if (rand_proto) {
            const float * rpe = rand_proto->data() + (size_t) k * r.rand_dim;
            float rsim = 0.0f;
            for (int o = 0; o < r.rand_dim; ++o) rsim += qr[o] * rpe[o];
            score += r.rand_weight * rsim;
        }
        if ((int) top.size() < r.topk || score > top.back().first) {
            bool dup = false;
            for (size_t j = 0; j < top.size(); ++j) {
                if (top[j].second == k) { dup = true; break; }
            }
            if (!dup) {
                top.push_back({score, k});
                std::sort(top.begin(), top.end(), [](const std::pair<float, int> & a,
                                                     const std::pair<float, int> & b) {
                    return a.first > b.first;
                });
                if ((int) top.size() > r.topk) top.pop_back();
            }
        }
    }
    std::vector<float> scene((size_t) r.target_dim, 0.0f);
    for (const auto & e : top) {
        const float * s = proto_scene.data() + (size_t) e.second * r.target_dim;
        for (int j = 0; j < r.target_dim; ++j) scene[(size_t) j] += s[j];
    }
    for (int j = 0; j < r.target_dim; ++j) scene[(size_t) j] /= (float) top.size();
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return tj_fields_from_scene(r, scene.data());
}

} // namespace

std::string threejs_scene_generate(const common_params & params,
                                   llama_model * model,
                                   const std::string & model_name,
                                   const std::string & prompt,
                                   double & seconds,
                                   std::string & err) {
    auto & r = rt();
    std::lock_guard<std::mutex> lock(r.mutex);
    const auto t0 = std::chrono::steady_clock::now();
    if (!tj_ensure_locked(r, params, model, model_name, false, err)) {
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
        err = "tokenize failed for the three.js scene prompt";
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
            err = "scene prompt batch add failed";
            return {};
        }
        llama_pos pos = (llama_pos) i;
        if (!llama_batch_ext_set_pos(r.batch, idx, &pos) ||
            !llama_batch_ext_set_output_embd(r.batch, idx, true)) {
            err = "scene prompt batch pos/embd failed";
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
    return tj_head_from_mean(r, mean, t0, seconds, err);
}

std::string threejs_scene_generate_image(const common_params & params,
                                         llama_model * model,
                                         const std::string & model_name,
                                         mtmd_context * mctx,
                                         const std::string & marker,
                                         const std::string & image_b64,
                                         double & seconds,
                                         std::string & err) {
    auto & r = image_rt();
    std::lock_guard<std::mutex> lock(r.mutex);
    const auto t0 = std::chrono::steady_clock::now();
    if (!tj_ensure_locked(r, params, model, model_name, true, err)) {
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
            err = "unsupported media chunk for the three.js scene head";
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
    return tj_head_from_mean(r, mean, t0, seconds, err);
}

void threejs_scene_shutdown() {
    {
        auto & r = rt();
        std::lock_guard<std::mutex> lock(r.mutex);
        tj_free_locked(r);
    }
    {
        auto & r = image_rt();
        std::lock_guard<std::mutex> lock(r.mutex);
        tj_free_locked(r);
    }
}
