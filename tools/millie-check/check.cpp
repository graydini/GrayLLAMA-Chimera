// Compare two GGUF files tensor-by-tensor: dequantize several windows spread
// over each same-named tensor and report the worst Pearson correlation.
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static std::map<std::string, int64_t> collect(struct gguf_context * ctx) {
    std::map<std::string, int64_t> m;
    int64_t n = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n; ++i) {
        m[gguf_get_tensor_name(ctx, i)] = i;
    }
    return m;
}

static int64_t tensor_nelem_gguf(struct gguf_context * ctx, int64_t id) {
    const enum ggml_type type = gguf_get_tensor_type(ctx, id);
    return (int64_t) gguf_get_tensor_size(ctx, id) / ggml_type_size(type) * ggml_blck_size(type);
}

static bool load_win(const char * path, struct gguf_context * ctx, int64_t id, int64_t elem_off, int64_t n_el, std::vector<float> & out) {
    const enum ggml_type type = gguf_get_tensor_type(ctx, id);
    const ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float || !tr->is_quantized) {
        return false;
    }
    const int64_t bs = ggml_blck_size(type);
    elem_off = (elem_off / bs) * bs;
    const int64_t n = (n_el / bs) * bs;
    if (n <= 0) return false;
    const size_t bytes = ggml_row_size(type, n);
    const size_t off = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, id) + ggml_row_size(type, elem_off);
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    std::vector<char> buf(bytes);
    if (fseek(f, (long) off, SEEK_SET) != 0 || fread(buf.data(), 1, bytes, f) != bytes) {
        fclose(f);
        return false;
    }
    fclose(f);
    out.resize(n);
    tr->to_float(buf.data(), out.data(), n);
    return true;
}

static double corr_window(const char * pa, struct gguf_context * A, int64_t ia,
                          const char * pb, struct gguf_context * B, int64_t ib,
                          int64_t elem_off, int64_t n, double * ratio) {
    std::vector<float> a, b;
    if (!load_win(pa, A, ia, elem_off, n, a)) return -2;
    if (!load_win(pb, B, ib, elem_off, n, b)) return -2;
    const int64_t m = std::min<int64_t>(a.size(), b.size());
    double sa = 0, sb = 0;
    for (int64_t i = 0; i < m; ++i) { sa += a[i]; sb += b[i]; }
    sa /= m; sb /= m;
    double va = 0, vb = 0, cov = 0;
    for (int64_t i = 0; i < m; ++i) {
        const double da = a[i] - sa, db = b[i] - sb;
        va += da*da; vb += db*db; cov += da*db;
    }
    *ratio = va > 0 ? sqrt(vb/va) : 0.0;
    return (va > 0 && vb > 0) ? cov / sqrt(va*vb) : 0.0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s A.gguf B.gguf [nvals]\n", argv[0]);
        return 1;
    }
    const int64_t nvals = argc > 3 ? atoll(argv[3]) : 1024;

    struct ggml_init_params ip = { 16u*1024u*1024u, nullptr, true };
    struct ggml_context * gctx = ggml_init(ip);
    (void) gctx;

    struct gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * A = gguf_init_from_file(argv[1], p);
    struct gguf_context * B = gguf_init_from_file(argv[2], p);
    if (!A || !B) { fprintf(stderr, "failed to open\n"); return 1; }
    auto ma = collect(A);
    auto mb = collect(B);
    int shown = 0;
    for (auto & kv : mb) {
        auto it = ma.find(kv.first);
        if (it == ma.end()) continue;
        const int64_t n_el = std::min(tensor_nelem_gguf(A, it->second), tensor_nelem_gguf(B, kv.second));
        if (n_el < nvals) continue;
        double worst = 1.0, ratio = 0;
        bool ok = true;
        for (int w = 0; w < 4 && ok; ++w) {
            const int64_t off = (int64_t) ((double) (n_el - nvals) * w / 3.0);
            double r = 0;
            const double c = corr_window(argv[1], A, it->second, argv[2], B, kv.second, std::max<int64_t>(off, 0), nvals, &r);
            if (c == -2) { ok = false; break; }
            if (c < worst) { worst = c; ratio = r; }
        }
        if (!ok) continue;
        printf("%-46s corr=%7.4f ratio=%6.3f\n", kv.first.c_str(), worst, ratio);
        ++shown;
    }
    fprintf(stderr, "compared %d tensors\n", shown);
    gguf_free(A); gguf_free(B);
    return 0;
}
