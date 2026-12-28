// Native Jeveration endpoint for llama-server.
//
// No Python process and no second backbone loader: the engine attaches to the
// llama_model already loaded by llama-server and runs the Jeveration head, state,
// sampling and codec as ggml graphs. Image-to-image and dense prediction use the
// server's own mtmd vision projector (mmproj) and llama.cpp's vision embeddings.

#include "server-jeveration.h"

#include "base64.hpp"
#include "chat-auto-parser-helpers.h"
#include "common.h"
#include "ggml-backend.h"
#include "jeveration/engine.h"
#include "jeveration/teveration.h"
#include "threejs/scene_head.h"
#include "svg/svg_head.h"
#include "json.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "server-common.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct jeveration_server_runtime {
    std::mutex mutex;
    jev_engine * engine = nullptr;
    tev_engine * tev = nullptr;
    llama_model * shared_model = nullptr;
    mtmd_context * mctx = nullptr;
    std::string model_name;
    std::string mode;
};

jeveration_server_runtime & jeveration_runtime() {
    static jeveration_server_runtime rt;
    return rt;
}

std::unique_ptr<server_http_res> make_json(int status, const json & body) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = body.dump();
    return res;
}

std::unique_ptr<server_http_res> make_error(enum error_type type, const std::string & detail) {
    const json error = format_error_response(detail, type);
    return make_json(json_value(error, "code", 500), json{{"error", error}});
}

std::string jev_home_path(const std::string & rel) {
    const char * home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !*home) {
        home = std::getenv("USERPROFILE");
    }
#endif
    if (home && *home) {
        return (std::filesystem::path(home) / rel).string();
    }
    return rel;
}

std::string jev_path(const char * env, const std::string & def) {
    const char * v = std::getenv(env);
    return (v && *v) ? std::string(v) : def;
}

std::string jev_model_stem(std::string name) {
    std::string stem = std::filesystem::path(name).filename().string();
    if (stem.size() > 5) {
        std::string ext = stem.substr(stem.size() - 5);
        std::transform(ext.begin(), ext.end(), ext.begin(),
                [](unsigned char c) { return (char) std::tolower(c); });
        if (ext == ".gguf") {
            stem.resize(stem.size() - 5);
        }
    }
    return stem;
}

std::string jev_find_bridge(const common_params & params, const std::string & model_name) {
    if (const char * explicit_path = std::getenv("JEVERATION_BRIDGE")) {
        if (*explicit_path) {
            return std::string(explicit_path);
        }
    }
    const std::string dir = jev_path("JEVERATION_BRIDGE_DIR", jev_home_path("jeveration-gguf"));
    std::vector<std::string> stems;
    auto add_stem = [&](const std::string & raw) {
        const std::string stem = jev_model_stem(raw);
        if (!stem.empty() && std::find(stems.begin(), stems.end(), stem) == stems.end()) {
            stems.push_back(stem);
        }
    };
    add_stem(model_name);
    if (!params.model.path.empty()) {
        add_stem(params.model.path);
    }
    for (const std::string & stem : stems) {
        const std::string candidates[] = {
            dir + "/jeveration-bridge-" + stem + ".gguf",
            dir + "/" + stem + ".gguf",
        };
        for (const std::string & path : candidates) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(path, ec)) {
                return path;
            }
        }
    }
    return {};
}

std::string jev_active_model_path(const common_params & params, const std::string & model_name) {
    if (!params.model.path.empty()) {
        return params.model.path;
    }
    return model_name;
}

bool jev_use_teveration(const common_params & params, const std::string & model_name) {
    if (const char * mode = std::getenv("JEVERATION_ENGINE")) {
        if (*mode) {
            std::string m(mode);
            std::transform(m.begin(), m.end(), m.begin(),
                    [](unsigned char c) { return (char) std::tolower(c); });
            if (m == "jeveration") return false;
            if (m == "teveration") return true;
        }
    }
    return tev_is_single_file(jev_active_model_path(params, model_name));
}

// caller holds runtime mutex
jev_engine * ensure_engine_locked(
        jeveration_server_runtime & rt,
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name,
        std::string & err) {
    if (rt.engine && rt.shared_model == model && rt.mctx == mctx && rt.mode == "jeveration") {
        return rt.engine;
    }
    if (!model) {
        err = "llama-server has no loaded model to use as the Jeveration backbone";
        return nullptr;
    }
    if (rt.engine) {
        jev_engine_free(rt.engine);
        rt.engine = nullptr;
    }
    if (rt.tev) {
        tev_engine_free(rt.tev);
        rt.tev = nullptr;
    }
    rt.mode.clear();
    jev_engine_params ep;
    ep.shared_model = model;
    ep.mctx = mctx;
    ep.head_gguf  = jev_path("JEVERATION_HEAD", jev_home_path("jeveration-gguf/jeveration-head.gguf"));
    ep.codec_gguf = jev_path("JEVERATION_CODEC", jev_home_path("jeveration-gguf/jeveration-codec.gguf"));
    ep.lora_gguf  = jev_path("JEVERATION_LORA", jev_home_path("jeveration-gguf/jeveration-lora.gguf"));
    ep.bridge_gguf = jev_find_bridge(params, model_name);
    ep.clip_dir   = jev_path("JEVERATION_CLIP", jev_home_path("Jeveration/models/clip"));
    ep.n_gpu_layers = 99;
    ep.n_threads = std::max(1, params.cpuparams.n_threads);
    ep.n_ctx = 2048;
    rt.engine = jev_engine_load(ep, err);
    if (!rt.engine) {
        return nullptr;
    }
    rt.shared_model = model;
    rt.mctx = mctx;
    rt.model_name = model_name;
    rt.mode = "jeveration";
    LOG_INF("jeveration: native engine ready on backbone '%s' (vision %s)\n",
            model_name.c_str(), mctx ? "on" : "off");
    return rt.engine;
}

// caller holds runtime mutex
tev_engine * ensure_teveration_locked(
        jeveration_server_runtime & rt,
        const common_params & params,
        llama_model * model,
        const std::string & model_name,
        const std::string & model_path,
        std::string & err) {
    if (rt.tev && rt.shared_model == model && rt.mode == "teveration") {
        return rt.tev;
    }
    if (!model) {
        err = "llama-server has no loaded model to use as the Teveration backbone";
        return nullptr;
    }
    if (rt.tev) {
        tev_engine_free(rt.tev);
        rt.tev = nullptr;
    }
    if (rt.engine) {
        jev_engine_free(rt.engine);
        rt.engine = nullptr;
    }
    rt.mode.clear();
    tev_engine_params ep;
    ep.model_path = model_path;
    ep.shared_model = model;
    ep.n_gpu_layers = 99;
    ep.n_threads = std::max(1, params.cpuparams.n_threads);
    ep.use_gpu = true;
    rt.tev = tev_engine_load(ep, err);
    if (!rt.tev) {
        return nullptr;
    }
    rt.shared_model = model;
    rt.mctx = nullptr;
    rt.model_name = model_name;
    rt.mode = "teveration";
    LOG_INF("jeveration: Teveration-2 single-file engine ready on backbone '%s' (device %s, vision %s); separate Jeveration parts and --mmproj are off\n",
            model_name.c_str(), tev_engine_backend_name(rt.tev).c_str(), tev_engine_has_vision(rt.tev) ? "on" : "off");
    return rt.tev;
}

// ---------------------------------------------------------------------------
// Jeveration task texts (kept identical to Jeveration's config.py / pipeline.py)
// ---------------------------------------------------------------------------

const char * const NYU13[13] = {
    "bed", "books", "ceiling", "chair", "floor", "furniture", "objects",
    "picture", "sofa", "table", "tv", "wall", "window",
};

const char * const STYLE_PREFIX = "Edit the image: ";

bool jev_i2i_task_valid(const std::string & task) {
    return task == "hed" || task == "depth" || task == "colorize" ||
           task == "anime" || task == "ghibli" || task == "watercolor";
}

bool jev_i2i_texts(const std::string & task, const std::string & caption,
                   std::string & instruction, std::string & decoder_text, int & decoder_task_id) {
    if (task == "hed") {
        std::string ins = "Generate an image that follows this soft edge map. {cap}";
        const std::string ph = "{cap}";
        const size_t pos = ins.find(ph);
        ins.replace(pos, ph.size(), caption);
        instruction = ins;
        decoder_text = caption;
        decoder_task_id = 1;
        return true;
    }
    if (task == "depth") {
        std::string ins = "Generate an image with this depth map. {cap}";
        const std::string ph = "{cap}";
        const size_t pos = ins.find(ph);
        ins.replace(pos, ph.size(), caption);
        instruction = ins;
        decoder_text = caption;
        decoder_task_id = 2;
        return true;
    }
    if (task == "colorize") {
        const std::string ins = "Colorize this black-and-white photo.";
        instruction = ins;
        decoder_text = ins;
        decoder_task_id = 3;
        return true;
    }
    if (task == "anime") {
        decoder_text = "Convert this image into a clean modern anime illustration, keep the same composition.";
        instruction = STYLE_PREFIX + decoder_text;
        decoder_task_id = 4;
        return true;
    }
    if (task == "ghibli") {
        decoder_text = "Transform this photo into a Studio Ghibli style anime illustration, keep the same composition and subjects.";
        instruction = STYLE_PREFIX + decoder_text;
        decoder_task_id = 4;
        return true;
    }
    if (task == "watercolor") {
        decoder_text = "Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, visible paper texture, light pencil lines. Keep the same composition, people and objects in the same places.";
        instruction = STYLE_PREFIX + decoder_text;
        decoder_task_id = 4;
        return true;
    }
    return false;
}

const char * jev_dense_instruction(const char * task) {
    if (strcmp(task, "seg") == 0) {
        return "Segment the image: give every pixel one of these classes: "
               "bed, books, ceiling, chair, floor, furniture, objects, picture, sofa, table, tv, wall, window.";
    }
    if (strcmp(task, "depth") == 0) {
        return "Estimate the depth of every pixel of the image, in meters.";
    }
    if (strcmp(task, "normal") == 0) {
        return "Estimate the surface normal of every pixel of the image.";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// image helpers
// ---------------------------------------------------------------------------

struct jev_decoded_image {
    std::vector<uint8_t> rgb;
    int w = 0;
    int h = 0;
};

bool jev_decode_image_b64(mtmd_context * mctx, const std::string & b64,
                          jev_decoded_image & out, std::string & err) {
    if (!mctx) {
        err = "vision projector (mmproj) is not loaded; start llama-server with --mmproj";
        return false;
    }
    if (b64.empty()) {
        err = "Upload an image first.";
        return false;
    }
    std::string data = b64;
    const size_t comma = data.find(',');
    if (comma != std::string::npos) {
        data = data.substr(comma + 1);
    }
    std::string raw;
    try {
        raw = base64::decode(data);
    } catch (const std::exception & e) {
        err = std::string("Could not read the uploaded image: ") + e.what();
        return false;
    }
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_buf(
            mctx, (const unsigned char *) raw.data(), raw.size(), false, opt);
    if (!wrap.bitmap) {
        err = "Could not read the uploaded image.";
        return false;
    }
    const int w = (int) mtmd_bitmap_get_nx(wrap.bitmap);
    const int h = (int) mtmd_bitmap_get_ny(wrap.bitmap);
    const unsigned char * px = mtmd_bitmap_get_data(wrap.bitmap);
    const size_t nbytes = (size_t) w * (size_t) h * 3;
    if (!px || w <= 0 || h <= 0 || mtmd_bitmap_get_n_bytes(wrap.bitmap) < nbytes) {
        mtmd_bitmap_free(wrap.bitmap);
        err = "Could not read the uploaded image.";
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(px, px + nbytes);
    mtmd_bitmap_free(wrap.bitmap);
    return true;
}

bool jev_decode_image_b64_stb(const std::string & b64, jev_decoded_image & out, std::string & err) {
    if (b64.empty()) {
        err = "Upload an image first.";
        return false;
    }
    std::string data = b64;
    const size_t comma = data.find(',');
    if (comma != std::string::npos) {
        data = data.substr(comma + 1);
    }
    std::string raw;
    try {
        raw = base64::decode(data);
    } catch (const std::exception & e) {
        err = std::string("Could not read the uploaded image: ") + e.what();
        return false;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char * px = stbi_load_from_memory((const unsigned char *) raw.data(), (int) raw.size(), &w, &h, &comp, 3);
    if (!px || w <= 0 || h <= 0) {
        if (px) stbi_image_free(px);
        err = "Could not read the uploaded image.";
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(px, px + (size_t) w * h * 3);
    stbi_image_free(px);
    return true;
}

double jev_cubic_weight(double t) {
    t = std::fabs(t);
    const double a = -0.5;
    if (t <= 1.0) return (a + 2.0) * t * t * t - (a + 3.0) * t * t + 1.0;
    if (t < 2.0) return a * t * t * t - 5.0 * a * t * t + 8.0 * a * t - 4.0 * a;
    return 0.0;
}

void jev_resize_bicubic(const uint8_t * src, int sw, int sh, int dw, int dh, std::vector<uint8_t> & dst) {
    if (sw == dw && sh == dh) {
        dst.assign(src, src + (size_t) sw * sh * 3);
        return;
    }
    std::vector<float> tmp((size_t) sh * dw * 3);
    const double sx_scale = (double) sw / (double) dw;
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const double sx = (x + 0.5) * sx_scale - 0.5;
            const int ix = (int) std::floor(sx);
            const double fx = sx - (double) ix;
            double wsum = 0.0;
            for (int k = -1; k <= 2; ++k) wsum += jev_cubic_weight(fx - (double) k);
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int k = -1; k <= 2; ++k) {
                    const int px = std::clamp(ix + k, 0, sw - 1);
                    acc += jev_cubic_weight(fx - (double) k) * (double) src[((size_t) y * sw + px) * 3 + c];
                }
                tmp[((size_t) y * dw + x) * 3 + c] = (float) (wsum != 0.0 ? acc / wsum : 0.0);
            }
        }
    }
    dst.resize((size_t) dw * dh * 3);
    const double sy_scale = (double) sh / (double) dh;
    for (int y = 0; y < dh; ++y) {
        const double sy = (y + 0.5) * sy_scale - 0.5;
        const int iy = (int) std::floor(sy);
        const double fy = sy - (double) iy;
        double wsum = 0.0;
        for (int k = -1; k <= 2; ++k) wsum += jev_cubic_weight(fy - (double) k);
        for (int x = 0; x < dw; ++x) {
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int k = -1; k <= 2; ++k) {
                    const int py = std::clamp(iy + k, 0, sh - 1);
                    acc += jev_cubic_weight(fy - (double) k) * (double) tmp[((size_t) py * dw + x) * 3 + c];
                }
                const double v = wsum != 0.0 ? acc / wsum : 0.0;
                dst[((size_t) y * dw + x) * 3 + c] =
                        (uint8_t) std::clamp<long>(std::lround(v), 0, 255);
            }
        }
    }
}

// shorter side to size (bicubic), centre crop
void jev_load_square_rgb(const uint8_t * rgb, int w, int h, int size, std::vector<uint8_t> & out) {
    if (w == size && h == size) {
        out.assign(rgb, rgb + (size_t) size * size * 3);
        return;
    }
    const double s = (double) size / (double) std::min(w, h);
    const int nw = std::max(size, (int) std::llround((double) w * s));
    const int nh = std::max(size, (int) std::llround((double) h * s));
    std::vector<uint8_t> scaled;
    jev_resize_bicubic(rgb, w, h, nw, nh, scaled);
    const int l = (nw - size) / 2;
    const int t = (nh - size) / 2;
    out.resize((size_t) size * size * 3);
    for (int y = 0; y < size; ++y) {
        std::memcpy(out.data() + (size_t) y * size * 3,
                    scaled.data() + ((size_t) (t + y) * nw + l) * 3,
                    (size_t) size * 3);
    }
}

// BT.601 luma, three equal channels
void jev_to_gray(std::vector<uint8_t> & rgb) {
    for (size_t i = 0; i + 2 < rgb.size(); i += 3) {
        const double y = 0.299 * (double) rgb[i] + 0.587 * (double) rgb[i + 1] + 0.114 * (double) rgb[i + 2];
        const long v = std::clamp<long>(std::lround(y), 0, 255);
        rgb[i] = rgb[i + 1] = rgb[i + 2] = (uint8_t) v;
    }
}

void jev_render_tev_dense(const tev_dense_result & r, const std::vector<uint8_t> & pic,
                          std::vector<std::vector<uint8_t>> & views, std::string & classes,
                          float & depth_min, float & depth_max) {
    static const uint8_t palette[13][3] = {
        {230, 159, 0}, {204, 121, 167}, {240, 228, 186}, {213, 94, 0}, {166, 118, 82},
        {86, 180, 233}, {0, 158, 115}, {240, 200, 60}, {180, 70, 110}, {120, 90, 200},
        {40, 40, 40}, {200, 205, 215}, {110, 200, 230},
    };
    static const float ramp[5][3] = {
        {252.0f, 253.0f, 191.0f}, {252.0f, 137.0f, 97.0f}, {183.0f, 55.0f, 121.0f},
        {81.0f, 18.0f, 124.0f}, {0.0f, 0.0f, 4.0f},
    };
    const size_t px = (size_t) r.width * r.height;
    views.assign(3, std::vector<uint8_t>(px * 3, 0));
    if (r.seg.size() == px) {
        uint32_t mask = 0;
        for (size_t i = 0; i < px; ++i) {
            const int cls = r.seg[i] % 13;
            mask |= 1u << cls;
            for (int c = 0; c < 3; ++c) {
                const float src = i * 3 + c < pic.size() ? (float) pic[i * 3 + c] : 0.0f;
                views[0][i * 3 + c] = (uint8_t) std::clamp<long>(
                        std::lround(0.85f * (float) palette[cls][c] + 0.15f * src), 0, 255);
            }
        }
        for (int i = 0; i < 13; ++i) {
            if (mask & (1u << i)) {
                if (!classes.empty()) classes += ", ";
                classes += i < (int) r.classes.size() ? r.classes[i] : NYU13[i];
            }
        }
    }
    depth_min = depth_max = 0.0f;
    if (r.depth.size() == px && px > 0) {
        std::vector<float> sorted = r.depth;
        std::sort(sorted.begin(), sorted.end());
        const float lo = sorted[(size_t) (0.02 * (double) (px - 1))];
        const float hi = sorted[(size_t) (0.98 * (double) (px - 1))];
        const float span = std::max(hi - lo, 1e-3f);
        depth_min = sorted.front();
        depth_max = sorted.back();
        for (size_t i = 0; i < px; ++i) {
            const float t = std::clamp((r.depth[i] - lo) / span, 0.0f, 1.0f) * 4.0f;
            const int k = std::min((int) t, 3);
            const float frac = t - (float) k;
            for (int c = 0; c < 3; ++c) {
                const float val = ramp[k][c] * (1.0f - frac) + ramp[k + 1][c] * frac;
                views[1][i * 3 + c] = (uint8_t) std::clamp<long>(std::lround(val), 0, 255);
            }
        }
    }
    if (r.normal.size() == px * 3) {
        for (size_t i = 0; i < px * 3; ++i) {
            const float v = std::clamp(r.normal[i], -1.0f, 1.0f);
            views[2][i] = (uint8_t) std::clamp<long>(std::lround((v + 1.0f) * 127.5f), 0, 255);
        }
    }
}

} // namespace

void server_jeveration_prepare_model(common_params & params, const std::string & model_name) {
    tev_single_info sinfo;
    if (!tev_is_single_file(jev_active_model_path(params, model_name), &sinfo)) {
        return;
    }
    if (!params.mmproj.path.empty() || !params.mmproj.url.empty()) {
        LOG_INF("jeveration: Teveration single-file model: ignoring separate --mmproj '%s'\n",
                params.mmproj.path.c_str());
    }
    // the vision tower is read from the model's own mmproj part; never load a sidecar projector
    params.mmproj = {};
    params.no_mmproj = true;
    // GrayLLAMA's CUDA Q4_0/Q8_0 MMQ tiles are not repeatable for the Teveration adapter; arm the
    // dequantize + cuBLAS route before the server warms up the backbone (where the MMQ limit is cached).
    if (!std::getenv("GGML_CUDA_Q_MMQ_MAX_BATCH")) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_Q_MMQ_MAX_BATCH", "0");
#else
        setenv("GGML_CUDA_Q_MMQ_MAX_BATCH", "0", 1);
#endif
    }
}

void server_jeveration_reserve_gpu_memory(common_params & params, const std::string & model_name) {
    if (!params.fit_params || params.n_ctx != 0 || params.fit_params_target.empty()) {
        return;
    }
    size_t dev_index = (size_t) -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
        std::string rname = name ? name : "";
        std::transform(rname.begin(), rname.end(), rname.begin(),
                [](unsigned char c) { return (char) std::tolower(c); });
        if (rname.find("cuda") != std::string::npos) {
            dev_index = i;
            break;
        }
    }
    if (dev_index >= params.fit_params_target.size()) {
        return;
    }

    auto regular_size = [](const std::string & path) -> size_t {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) {
            return 0;
        }
        const auto size = std::filesystem::file_size(path, ec);
        return ec ? 0 : (size_t) size;
    };

    tev_single_info sinfo;
    if (tev_is_single_file(jev_active_model_path(params, model_name), &sinfo)) {
        size_t reserve = 0;
        if (sinfo.has_image)   reserve += (size_t) sinfo.image_size;
        if (sinfo.has_adapter) reserve += (size_t) sinfo.adapter_size;
        if (sinfo.has_mmproj)  reserve += (size_t) sinfo.mmproj_size;
        // the image head, adapter, vision tower and their scratch buffers run beside the shared backbone
        reserve += (size_t) 2048 * 1024 * 1024;
        params.fit_params_target[dev_index] += reserve;
        LOG_INF("jeveration: Teveration single-file model: reserving %.0f MiB in the fit target for the image+adapter+vision parts\n",
                (double) reserve / (1024.0 * 1024.0));
        return;
    }

    const std::string head  = jev_path("JEVERATION_HEAD",  jev_home_path("jeveration-gguf/jeveration-head.gguf"));
    const std::string codec = jev_path("JEVERATION_CODEC", jev_home_path("jeveration-gguf/jeveration-codec.gguf"));
    const size_t head_bytes  = regular_size(head);
    const size_t codec_bytes = regular_size(codec);
    if (head_bytes == 0 || codec_bytes == 0) {
        return;
    }

    size_t reserve = head_bytes + codec_bytes;
    if (!std::getenv("JEV_NO_LORA")) {
        reserve += regular_size(jev_path("JEVERATION_LORA", jev_home_path("jeveration-gguf/jeveration-lora.gguf")));
    }
    const std::string bridge = jev_find_bridge(params, model_name);
    if (!bridge.empty()) {
        reserve += regular_size(bridge);
    }
    // the engine also builds its own short backbone context and the head/codec graphs
    reserve += (size_t) 2048 * 1024 * 1024;
    params.fit_params_target[dev_index] += reserve;
    LOG_INF("jeveration: reserving %.0f MiB in the fit target for the image engine\n",
            (double) reserve / (1024.0 * 1024.0));
}

void server_jeveration_shutdown() {
    auto & rt = jeveration_runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    if (rt.engine) {
        jev_engine_free(rt.engine);
        rt.engine = nullptr;
    }
    if (rt.tev) {
        tev_engine_free(rt.tev);
        rt.tev = nullptr;
    }
    rt.shared_model = nullptr;
    rt.mctx = nullptr;
    rt.model_name.clear();
    rt.mode.clear();
    threejs_scene_shutdown();
    svg_generator_shutdown();
}

std::unique_ptr<server_http_res> server_jeveration_backends(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name) {
    (void) params;
    (void) model;
    (void) mctx;
    const bool tev_mode = jev_use_teveration(params, model_name);
    const json out = {
        {"engine", tev_mode ? "teveration" : "jeveration"},
        {"backbones", json::array({json{{"id", model_name}, {"name", model_name}, {"current", true}}})},
        {"default", model_name},
        {"current", model_name},
        {"loaded", true},
        {"loading", false},
        {"healthy", true},
        {"error", nullptr},
        {"i2i_tasks", json::array({"hed", "depth", "colorize", "anime", "ghibli", "watercolor"})},
    };
    return make_json(200, out);
}

std::unique_ptr<server_http_res> server_jeveration_load(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name,
        const std::string & body) {
    (void) params;
    (void) model;
    (void) mctx;
    const json req = json::parse_no_throw(body);
    if (req.is_discarded() || !req.is_object()) {
        return make_error(ERROR_TYPE_INVALID_REQUEST, "invalid JSON body");
    }
    const std::string backbone = json_value(req, "backbone", std::string());
    if (!backbone.empty() && backbone != model_name) {
        return make_error(ERROR_TYPE_INVALID_REQUEST,
                "backbone '" + backbone +
                "' is not the model served here; choose it with the model field through the router");
    }
    return make_json(200, json{{"ok", true}, {"engine", jev_use_teveration(params, model_name) ? "teveration" : "jeveration"}, {"backbone", model_name}, {"name", model_name}, {"gpu", nullptr}});
}

std::unique_ptr<server_http_res> server_jeveration_generate(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name,
        const std::string & body) {
    // the engine shares the server's mtmd_context; serialize with chat image encoding
    std::lock_guard<std::recursive_mutex> mtmd_lock(server_mtmd_mutex());
    const json req = json::parse_no_throw(body);
    if (req.is_discarded() || !req.is_object()) {
        return make_error(ERROR_TYPE_INVALID_REQUEST, "invalid JSON body");
    }

    std::string task = trim_whitespace(json_value(req, "task", std::string()));
    if (task.empty()) {
        const std::string image_b64 = json_value(req, "image_b64", std::string());
        task = image_b64.empty() ? "text_to_image" : "image_to_image";
    }
    if (task == "threejs_scene") {
        const std::string prompt = json_value(req, "prompt", std::string());
        const std::string image_b64 = json_value(req, "image_b64", std::string());
        if (prompt.empty() && image_b64.empty()) {
            return make_error(ERROR_TYPE_INVALID_REQUEST,
                    "Write or paste a prompt, attach an image, or open a conversation first.");
        }
        double seconds = 0.0;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const std::string fields_str = image_b64.empty()
            ? threejs_scene_generate(params, model, model_name, prompt, seconds, err)
            : threejs_scene_generate_image(params, model, model_name, mctx, get_media_marker(), image_b64, seconds, err);
        if (fields_str.empty()) {
            return make_error(ERROR_TYPE_SERVER, err);
        }
        const json fields = json::parse(fields_str);
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        json result = {
            {"backbone", model_name},
            {"engine", "threejs_scene"},
            {"task", task},
            {"prompt", prompt},
            {"fields", fields},
            {"seconds", seconds},
            {"total_seconds", total},
        };
        return make_json(200, result);
    }
    if (task == "svg_generator") {
        const std::string prompt = json_value(req, "prompt", std::string());
        const std::string image_b64 = json_value(req, "image_b64", std::string());
        if (prompt.empty() && image_b64.empty()) {
            return make_error(ERROR_TYPE_INVALID_REQUEST,
                    "Write or paste a prompt, attach an image, or open a conversation first.");
        }
        double seconds = 0.0;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const std::string svg = image_b64.empty()
            ? svg_generator_generate(params, model, model_name, prompt, seconds, err)
            : svg_generator_generate_image(params, model, model_name, mctx, get_media_marker(), image_b64, seconds, err);
        if (svg.empty()) {
            return make_error(ERROR_TYPE_SERVER, err);
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        json result = {
            {"backbone", model_name},
            {"engine", "svg_generator"},
            {"task", task},
            {"prompt", prompt},
            {"svg", svg},
            {"seconds", seconds},
            {"total_seconds", total},
        };
        return make_json(200, result);
    }
    if (task != "text_to_image" && task != "image_to_image" && task != "dense") {
        return make_error(ERROR_TYPE_INVALID_REQUEST, "Unknown task: " + task);
    }
    const bool tev_mode = jev_use_teveration(params, model_name);
    const std::string model_path = jev_active_model_path(params, model_name);
    // dense prediction returns maps, not generated image tokens
    const bool keep_tokens = task != "dense" && json_value(req, "keep_tokens", false);

    long long seed_raw = json_value(req, "seed", (long long) 42);
    const long long seed_mod = (long long) (1LL << 31);
    const uint64_t seed = (uint64_t) (((seed_raw % seed_mod) + seed_mod) % seed_mod);

    bool has_size = false;
    int width = 512, height = 512;
    if (req.contains("width") || req.contains("height")) {
        width = json_value(req, "width", 0);
        height = json_value(req, "height", 0);
        if (width < 64 || height < 64 || width > 2048 || height > 2048) {
            return make_error(ERROR_TYPE_INVALID_REQUEST, "width and height must be between 64 and 2048 pixels.");
        }
        has_size = true;
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (task == "text_to_image") {
        const std::string prompt = trim_whitespace(json_value(req, "prompt", std::string()));
        if (prompt.empty()) {
            return make_error(ERROR_TYPE_INVALID_REQUEST, "Write a prompt first.");
        }

        std::vector<uint8_t> rgb(512 * 512 * 3);
        std::vector<int32_t> codes(128);
        std::string err;
        int kept_tokens = 0;
        {
            auto & rt = jeveration_runtime();
            std::lock_guard<std::mutex> lock(rt.mutex);
            if (tev_mode) {
                tev_engine * eng = ensure_teveration_locked(rt, params, model, model_name, model_path, err);
                if (!eng) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                if (!tev_engine_t2i(eng, prompt.c_str(), seed, rgb.data(), codes.data(), err)) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
            } else {
                jev_engine * eng = ensure_engine_locked(rt, params, model, mctx, model_name, err);
                if (!eng) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                if (!jev_engine_t2i(eng, prompt.c_str(), seed, rgb.data(), codes.data(), keep_tokens, err)) {
                    jev_engine_clear_kv(eng);
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                kept_tokens = keep_tokens ? jev_engine_kv_tokens(eng) : 0;
            }
        }

        std::vector<uint8_t> fitted;
        const uint8_t * out = rgb.data();
        int out_w = 512, out_h = 512;
        if (has_size) {
            server_image_fit_rgb(rgb.data(), 512, 512, width, height, fitted);
            out = fitted.data();
            out_w = width;
            out_h = height;
        }
        const std::string data_url = server_image_png_data_url(out, out_w, out_h);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        json result = {
            {"backbone", model_name},
            {"engine", tev_mode ? "teveration" : "jeveration"},
            {"backbone_name", model_name},
            {"task", task},
            {"seed", (long long) seed},
            {"gpu", nullptr},
            {"images", json::array({
                {{"label", "Generated image"}, {"b64", data_url}},
            })},
            {"prompt", prompt},
            {"keep_tokens", keep_tokens},
            {"kept_tokens", kept_tokens},
            {"seconds", seconds},
            {"note", has_size ? ("fitted to " + std::to_string(width) + " \xC3\x97 " + std::to_string(height)) : ""},
        };
        if (has_size) {
            result["width"] = width;
            result["height"] = height;
        }
        return make_json(200, result);
    }

    if (task == "image_to_image") {
        const std::string image_b64 = json_value(req, "image_b64", std::string());
        std::string i2i_task = trim_whitespace(json_value(req, "i2i_task", std::string("hed")));
        if (i2i_task.empty()) {
            i2i_task = "hed";
        }
        if (!jev_i2i_task_valid(i2i_task)) {
            return make_error(ERROR_TYPE_INVALID_REQUEST, "Unknown image-to-image task: " + i2i_task);
        }
        const std::string caption = trim_whitespace(json_value(req, "caption", std::string()));
        const bool from_photo = json_value(req, "from_photo", false);
        if (from_photo && (i2i_task == "hed" || i2i_task == "depth")) {
            return make_error(ERROR_TYPE_INVALID_REQUEST,
                    "from_photo=true needs the external HED / Depth Anything annotators, which are not part of the native engine; "
                    "send a precomputed edge or depth map as image_b64 with from_photo=false");
        }

        jev_decoded_image img;
        std::string err;
        const bool decoded = tev_mode ? jev_decode_image_b64_stb(image_b64, img, err)
                                      : jev_decode_image_b64(mctx, image_b64, img, err);
        if (!decoded) {
            return make_error(ERROR_TYPE_INVALID_REQUEST, err);
        }
        std::vector<uint8_t> source;
        std::string instruction, decoder_text;
        int decoder_task_id = 0;
        if (!tev_mode) {
            jev_load_square_rgb(img.rgb.data(), img.w, img.h, 512, source);
            if (i2i_task == "colorize") {
                jev_to_gray(source);
            }
            if (!jev_i2i_texts(i2i_task, caption, instruction, decoder_text, decoder_task_id)) {
                return make_error(ERROR_TYPE_INVALID_REQUEST, "Unknown image-to-image task: " + i2i_task);
            }
        }

        std::vector<uint8_t> out_rgb(512 * 512 * 3);
        std::vector<uint8_t> prepared_rgb(512 * 512 * 3);
        std::vector<int32_t> codes(128);
        int kept_tokens = 0;
        {
            auto & rt = jeveration_runtime();
            std::lock_guard<std::mutex> lock(rt.mutex);
            if (tev_mode) {
                tev_engine * eng = ensure_teveration_locked(rt, params, model, model_name, model_path, err);
                if (!eng) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                if (!tev_engine_i2i(eng, i2i_task.c_str(), caption.c_str(),
                                    img.rgb.data(), img.w, img.h, seed,
                                    out_rgb.data(), codes.data(), prepared_rgb.data(), err)) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
            } else {
                jev_engine * eng = ensure_engine_locked(rt, params, model, mctx, model_name, err);
                if (!eng) {
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                if (!jev_engine_i2i(eng, instruction.c_str(), decoder_text.c_str(), decoder_task_id,
                                    source.data(), seed, out_rgb.data(), codes.data(), keep_tokens, err)) {
                    jev_engine_clear_kv(eng);
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                kept_tokens = keep_tokens ? jev_engine_kv_tokens(eng) : 0;
            }
        }

        std::vector<uint8_t> fitted;
        const uint8_t * out = out_rgb.data();
        int out_w = 512, out_h = 512;
        if (has_size) {
            server_image_fit_rgb(out_rgb.data(), 512, 512, width, height, fitted);
            out = fitted.data();
            out_w = width;
            out_h = height;
        }
        const std::string prepared_url = server_image_png_data_url(tev_mode ? prepared_rgb.data() : source.data(), 512, 512);
        const std::string result_url = server_image_png_data_url(out, out_w, out_h);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        json result = {
            {"backbone", model_name},
            {"engine", tev_mode ? "teveration" : "jeveration"},
            {"backbone_name", model_name},
            {"task", task},
            {"seed", (long long) seed},
            {"gpu", nullptr},
            {"prepared", {{"label", "Prepared input"}, {"b64", prepared_url}}},
            {"images", json::array({
                {{"label", "Result"}, {"b64", result_url}},
            })},
            {"prompt", caption},
            {"i2i_task", i2i_task},
            {"from_photo", from_photo},
            {"keep_tokens", keep_tokens},
            {"kept_tokens", kept_tokens},
            {"seconds", seconds},
            {"note", has_size ? ("fitted to " + std::to_string(width) + " \xC3\x97 " + std::to_string(height)) : ""},
        };
        if (has_size) {
            result["width"] = width;
            result["height"] = height;
        }
        return make_json(200, result);
    }

    // dense prediction
    const std::string image_b64 = json_value(req, "image_b64", std::string());
    jev_decoded_image img;
    std::string err;
    const bool decoded = tev_mode ? jev_decode_image_b64_stb(image_b64, img, err)
                                  : jev_decode_image_b64(mctx, image_b64, img, err);
    if (!decoded) {
        return make_error(ERROR_TYPE_INVALID_REQUEST, err);
    }
    std::vector<uint8_t> picture;
    int pic_w = img.w, pic_h = img.h;
    if (std::max(img.w, img.h) > 1024) {
        const double scale = 1024.0 / (double) std::max(img.w, img.h);
        pic_w = std::max(1, (int) std::llround((double) img.w * scale));
        pic_h = std::max(1, (int) std::llround((double) img.h * scale));
        jev_resize_bicubic(img.rgb.data(), img.w, img.h, pic_w, pic_h, picture);
    } else {
        picture = img.rgb;
    }

    static const char * const dense_tasks[3] = { "seg", "depth", "normal" };
    static const char * const dense_labels[3] = { "Segmentation", "Depth", "Normals" };
    std::vector<std::vector<uint8_t>> views(3);
    std::string classes;
    float depth_min = 0.0f, depth_max = 0.0f;
    if (tev_mode) {
        tev_dense_result r;
        {
            auto & rt = jeveration_runtime();
            std::lock_guard<std::mutex> lock(rt.mutex);
            tev_engine * eng = ensure_teveration_locked(rt, params, model, model_name, model_path, err);
            if (!eng) {
                return make_error(ERROR_TYPE_SERVER, err);
            }
            if (!tev_engine_dense(eng, picture.data(), pic_w, pic_h, r, err)) {
                return make_error(ERROR_TYPE_SERVER, err);
            }
        }
        jev_render_tev_dense(r, picture, views, classes, depth_min, depth_max);
    } else {
        jev_dense_info seg_info, depth_info;
        {
            auto & rt = jeveration_runtime();
            std::lock_guard<std::mutex> lock(rt.mutex);
            jev_engine * eng = ensure_engine_locked(rt, params, model, mctx, model_name, err);
            if (!eng) {
                return make_error(ERROR_TYPE_SERVER, err);
            }
            for (int t = 0; t < 3; ++t) {
                views[t].resize((size_t) pic_w * pic_h * 3);
                jev_dense_info info;
                if (!jev_engine_dense(eng, dense_tasks[t], jev_dense_instruction(dense_tasks[t]),
                                      picture.data(), pic_w, pic_h, views[t].data(), info, err)) {
                    jev_engine_clear_kv(eng);
                    return make_error(ERROR_TYPE_SERVER, err);
                }
                if (t == 0) seg_info = info;
                if (t == 1) depth_info = info;
            }
            jev_engine_clear_kv(eng);
        }
        for (int i = 0; i < 13; ++i) {
            if (seg_info.seg_class_mask & (1u << i)) {
                if (!classes.empty()) classes += ", ";
                classes += NYU13[i];
            }
        }
        depth_min = depth_info.depth_min;
        depth_max = depth_info.depth_max;
    }
    char note_buf[512];
    std::snprintf(note_buf, sizeof(note_buf), "depth %.2f to %.2f m; classes: %s",
                  (double) depth_min, (double) depth_max, classes.c_str());

    json images = json::array();
    for (int t = 0; t < 3; ++t) {
        images.push_back({
            {"label", dense_labels[t]},
            {"b64", server_image_png_data_url(views[t].data(), pic_w, pic_h)},
        });
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json result = {
        {"backbone", model_name},
        {"engine", tev_mode ? "teveration" : "jeveration"},
        {"backbone_name", model_name},
        {"task", task},
        {"seed", (long long) seed},
        {"gpu", nullptr},
        {"images", images},
        {"prompt", ""},
        {"keep_tokens", false},
        {"kept_tokens", 0},
        {"seconds", seconds},
        {"note", note_buf},
    };
    if (has_size) {
        result["width"] = width;
        result["height"] = height;
    }
    return make_json(200, result);
}
