// Standalone driver for the native Open-MAGVIT2 tokenizer.
//
// Usage:
//   llama-openmagvit2 <model.gguf> encode <in_rgb512.raw> <out_codes.i32> [--gpu] [--threads N]
//   llama-openmagvit2 <model.gguf> decode <in_codes.i32> <out_rgb512.raw> [--gpu] [--threads N]
//   llama-openmagvit2 <model.gguf> roundtrip <in_rgb512.raw> <out_rgb512.raw> [--gpu] [--threads N]
//
// RGB input/output is raw uint8 512*512*3 HWC; codes are raw int32 (1024 values).
#include "openmagvit2.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static bool read_file(const std::string & path, void * data, size_t bytes) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t n = std::fread(data, 1, bytes, f);
    std::fclose(f);
    return n == bytes;
}

static bool write_file(const std::string & path, const void * data, size_t bytes) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = std::fwrite(data, 1, bytes, f);
    std::fclose(f);
    return n == bytes;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.gguf encode|decode|roundtrip <in> <out> [--gpu] [--threads N]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    const std::string cmd = argv[2];
    const std::string in_path = argv[3];
    const std::string out_path = argc > 4 ? argv[4] : "";
    omv2_params p;
    p.gguf = model;
    p.n_gpu_layers = 0;
    p.n_threads = 4;
    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) p.n_gpu_layers = 1;
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) p.n_threads = std::atoi(argv[++i]);
    }
    std::string err;
    omv2 * m = omv2_load(p, err);
    if (!m) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int S = omv2_image_size(m);
    const int N = omv2_tokens(m);
    std::vector<uint8_t> rgb((size_t) S * S * 3);
    std::vector<int32_t> codes(N);
    bool ok = false;
    if (cmd == "encode") {
        if (!read_file(in_path, rgb.data(), rgb.size())) {
            std::fprintf(stderr, "cannot read %s\n", in_path.c_str());
        } else {
            auto t0 = std::chrono::steady_clock::now();
            ok = omv2_encode(m, rgb.data(), codes.data(), err);
            auto t1 = std::chrono::steady_clock::now();
            if (ok && !write_file(out_path, codes.data(), (size_t) N * sizeof(int32_t))) {
                std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
                ok = false;
            }
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            std::set<int32_t> uniq(codes.begin(), codes.end());
            std::printf("{\"encode_seconds\":%.3f,\"tokens\":%d,\"codes_unique\":%d}\n", sec, N, (int) uniq.size());
        }
    } else if (cmd == "decode") {
        if (!read_file(in_path, codes.data(), (size_t) N * sizeof(int32_t))) {
            std::fprintf(stderr, "cannot read %s\n", in_path.c_str());
        } else {
            auto t0 = std::chrono::steady_clock::now();
            ok = omv2_decode(m, codes.data(), rgb.data(), err);
            auto t1 = std::chrono::steady_clock::now();
            if (ok && !write_file(out_path, rgb.data(), rgb.size())) {
                std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
                ok = false;
            }
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            std::printf("{\"decode_seconds\":%.3f}\n", sec);
        }
    } else if (cmd == "roundtrip") {
        if (!read_file(in_path, rgb.data(), rgb.size())) {
            std::fprintf(stderr, "cannot read %s\n", in_path.c_str());
        } else {
            std::vector<uint8_t> rt(rgb.size());
            auto t0 = std::chrono::steady_clock::now();
            ok = omv2_encode(m, rgb.data(), codes.data(), err);
            auto t1 = std::chrono::steady_clock::now();
            if (ok) ok = omv2_decode(m, codes.data(), rt.data(), err);
            auto t2 = std::chrono::steady_clock::now();
            if (ok && !write_file(out_path, rt.data(), rt.size())) {
                std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
                ok = false;
            }
            std::set<int32_t> uniq(codes.begin(), codes.end());
            std::printf("{\"encode_seconds\":%.3f,\"decode_seconds\":%.3f,\"tokens\":%d,\"codes_unique\":%d}\n",
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(), N, (int) uniq.size());
        }
    } else {
        std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    }
    if (!ok && !err.empty()) {
        std::fprintf(stderr, "failed: %s\n", err.c_str());
    }
    omv2_free(m);
    return ok ? 0 : 1;
}
