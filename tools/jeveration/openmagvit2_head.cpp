#include "openmagvit2_head.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct omv2_head_w {
    int in_dim = 0;
    int hid = 0;
    int out_dim = 0;
    int gh = 0;
    int gw = 0;
    std::vector<float> w1, b1, w2, b2, w3, b3;
};

bool read_vec(FILE * f, std::vector<float> & v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(float), n, f) == n;
}

bool load_head_file(const std::string & path, omv2_head_w & w, std::string & err) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open Open-MAGVIT2 head weights " + path;
        return false;
    }
    char magic[8];
    int32_t hdr[6];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "OMV2HD1", 7) != 0 ||
        std::fread(hdr, sizeof(int32_t), 6, f) != 6) {
        std::fclose(f);
        err = "bad Open-MAGVIT2 head weights header";
        return false;
    }
    const int version = hdr[0];
    w.in_dim = hdr[1];
    w.hid = hdr[2];
    w.out_dim = hdr[3];
    w.gh = hdr[4];
    w.gw = hdr[5];
    if (version != 1 || w.in_dim != 2048 || w.out_dim != 18 || w.gh * w.gw != 128 || w.hid <= 0) {
        std::fclose(f);
        err = "unsupported Open-MAGVIT2 head weights shape";
        return false;
    }
    const size_t din = (size_t) w.in_dim, hid = (size_t) w.hid, dout = (size_t) w.out_dim;
    const bool ok =
        read_vec(f, w.w1, din * hid) && read_vec(f, w.b1, hid) &&
        read_vec(f, w.w2, hid * hid) && read_vec(f, w.b2, hid) &&
        read_vec(f, w.w3, hid * dout) && read_vec(f, w.b3, dout);
    std::fclose(f);
    if (!ok) {
        err = "truncated Open-MAGVIT2 head weights " + path;
        return false;
    }
    return true;
}

} // namespace

bool omv2_head_generate(ggml_backend_t backend, const std::string & weights_path,
                        const float * u_128x2048, int32_t * out_codes_1024, std::string & err) {
    if (!backend || !u_128x2048 || !out_codes_1024) {
        err = "null Open-MAGVIT2 head request";
        return false;
    }
    omv2_head_w w;
    if (!load_head_file(weights_path, w, err)) return false;

    const int NIN = 128, DIN = w.in_dim, GH = w.gh, GW = w.gw;
    const int G = 32, GOUT = G * G, DOUT = w.out_dim;
    std::vector<float> norm((size_t) NIN * DIN);
    for (int t = 0; t < NIN; ++t) {
        const float * src = u_128x2048 + (size_t) t * DIN;
        double sum = 0.0;
        for (int c = 0; c < DIN; ++c) sum += (double) src[c];
        const float mean = (float) (sum / (double) DIN);
        double sq = 0.0;
        for (int c = 0; c < DIN; ++c) {
            const double d = (double) src[c] - (double) mean;
            sq += d * d;
        }
        const float sd = std::sqrt((float) (sq / (double) (DIN - 1)) + 1e-5f);
        float * dst = norm.data() + (size_t) t * DIN;
        for (int c = 0; c < DIN; ++c) dst[c] = (src[c] - mean) / sd;
    }

    std::vector<float> x((size_t) GOUT * DIN);
    for (int oy = 0; oy < G; ++oy) {
        float sy = ((float) oy + 0.5f) * (float) GH / (float) G - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        if (sy > (float) (GH - 1)) sy = (float) (GH - 1);
        const int y0 = (int) std::floor(sy);
        const int y1 = y0 + 1 < GH ? y0 + 1 : GH - 1;
        const float fy = sy - (float) y0;
        for (int ox = 0; ox < G; ++ox) {
            float sx = ((float) ox + 0.5f) * (float) GW / (float) G - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            if (sx > (float) (GW - 1)) sx = (float) (GW - 1);
            const int x0 = (int) std::floor(sx);
            const int x1 = x0 + 1 < GW ? x0 + 1 : GW - 1;
            const float fx = sx - (float) x0;
            const float * a = norm.data() + ((size_t) y0 * GW + x0) * DIN;
            const float * b = norm.data() + ((size_t) y0 * GW + x1) * DIN;
            const float * c = norm.data() + ((size_t) y1 * GW + x0) * DIN;
            const float * d = norm.data() + ((size_t) y1 * GW + x1) * DIN;
            float * o = x.data() + ((size_t) oy * G + ox) * DIN;
            for (int k = 0; k < DIN; ++k) {
                const float top = a[k] * (1.0f - fx) + b[k] * fx;
                const float bot = c[k] * (1.0f - fx) + d[k] * fx;
                o[k] = top * (1.0f - fy) + bot * fy;
            }
        }
    }

    ggml_init_params gp;
    std::memset(&gp, 0, sizeof(gp));
    gp.mem_size = 512 * 1024 * 1024;
    gp.mem_buffer = nullptr;
    gp.no_alloc = true;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        err = "Open-MAGVIT2 head graph init failed";
        return false;
    }
    const int H = w.hid;
    ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DIN, GOUT);
    ggml_tensor * W1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DIN, H);
    ggml_tensor * B1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * W2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, H);
    ggml_tensor * B2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * W3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, DOUT);
    ggml_tensor * B3 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, DOUT);
    ggml_set_input(X);
    ggml_tensor * h = ggml_add(ctx, ggml_mul_mat(ctx, W1, X), B1);
    h = ggml_gelu(ctx, h);
    h = ggml_add(ctx, ggml_mul_mat(ctx, W2, h), B2);
    h = ggml_gelu(ctx, h);
    ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, W3, h), B3);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
        err = "Open-MAGVIT2 head graph alloc failed";
        if (allocr) ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(W1, w.w1.data(), 0, w.w1.size() * sizeof(float));
    ggml_backend_tensor_set(B1, w.b1.data(), 0, w.b1.size() * sizeof(float));
    ggml_backend_tensor_set(W2, w.w2.data(), 0, w.w2.size() * sizeof(float));
    ggml_backend_tensor_set(B2, w.b2.data(), 0, w.b2.size() * sizeof(float));
    ggml_backend_tensor_set(W3, w.w3.data(), 0, w.w3.size() * sizeof(float));
    ggml_backend_tensor_set(B3, w.b3.data(), 0, w.b3.size() * sizeof(float));
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        err = "Open-MAGVIT2 head graph compute failed";
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }
    std::vector<float> out((size_t) GOUT * DOUT);
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    ggml_free(ctx);

    for (int t = 0; t < GOUT; ++t) {
        int32_t code = 0;
        const float * row = out.data() + (size_t) t * DOUT;
        for (int b = 0; b < DOUT; ++b) {
            if (row[b] > 0.0f) code |= (1 << b);
        }
        out_codes_1024[t] = code;
    }
    return true;
}
