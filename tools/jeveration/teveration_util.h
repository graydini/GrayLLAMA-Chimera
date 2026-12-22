// Small helpers of the Teveration runtime: .npy files (for tests and for handing results to Python), timing, logging.
// Ported from Teveration (https://github.com/DmitrofNETDev/Teveration-2), Apache-2.0.
#pragma once

#include "gguf.h"

#include <algorithm>
#include <thread>
#include <vector>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tev {

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] inline void fail(const std::string & msg) { throw std::runtime_error(msg); }

// Select the part of a Teveration one-file GGUF for the next gguf_init_* calls. Separate files ignore the part name.
struct gguf_part_guard {
    std::string prev;
    bool active = false;
    explicit gguf_part_guard(const char * part) : prev(gguf_get_part()) {
        if (part && *part) {
            gguf_set_part(part);
            active = true;
        }
    }
    ~gguf_part_guard() {
        if (active) {
            gguf_set_part(prev.c_str());
        }
    }
};

// A dense array read from / written to a .npy file. Only little-endian float32 ("<f4") and int32 ("<i4") in C order.
struct Npy {
    std::vector<int64_t> shape;
    std::vector<float>   f;
    std::vector<int32_t> i;
    bool is_int = false;

    int64_t count() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

inline Npy npy_load(const std::string & path) {
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) fail("cannot open " + path);
    unsigned char head[10];
    if (fread(head, 1, 10, fp) != 10 || memcmp(head, "\x93NUMPY", 6) != 0) { fclose(fp); fail(path + " is not a .npy file"); }
    size_t hlen = head[8] | (head[9] << 8);
    if (head[6] >= 2) {                     // version 2: a 4-byte header length
        unsigned char more[2];
        if (fread(more, 1, 2, fp) != 2) { fclose(fp); fail(path + ": truncated"); }
        hlen |= (size_t) more[0] << 16 | (size_t) more[1] << 24;
    }
    std::string h(hlen, ' ');
    if (fread(&h[0], 1, hlen, fp) != hlen) { fclose(fp); fail(path + ": truncated"); }
    Npy a;
    if (h.find("'<f4'") != std::string::npos) a.is_int = false;
    else if (h.find("'<i4'") != std::string::npos) a.is_int = true;
    else { fclose(fp); fail(path + ": only float32 and int32 arrays are supported"); }
    if (h.find("'fortran_order': False") == std::string::npos) { fclose(fp); fail(path + ": Fortran order is not supported"); }
    size_t p = h.find("'shape': (");
    if (p == std::string::npos) { fclose(fp); fail(path + ": no shape"); }
    p += 10;
    size_t q = h.find(')', p);
    std::string s = h.substr(p, q - p);
    size_t k = 0;
    while (k < s.size()) {
        while (k < s.size() && (s[k] == ' ' || s[k] == ',')) k++;
        if (k >= s.size()) break;
        a.shape.push_back(strtoll(s.c_str() + k, nullptr, 10));
        while (k < s.size() && s[k] != ',') k++;
    }
    const size_t n = (size_t) a.count();
    size_t got;
    if (a.is_int) { a.i.resize(n); got = fread(a.i.data(), 4, n, fp); }
    else          { a.f.resize(n); got = fread(a.f.data(), 4, n, fp); }
    fclose(fp);
    if (got != n) fail(path + ": truncated data");
    return a;
}

inline void npy_save_raw(const std::string & path, const void * data, const char * descr, const std::vector<int64_t> & shape) {
    std::string sh = "(";
    for (size_t k = 0; k < shape.size(); k++) sh += std::to_string(shape[k]) + (shape.size() == 1 || k + 1 < shape.size() ? "," : "");
    sh += ")";
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
    while ((10 + h.size() + 1) % 64 != 0) h += ' ';
    h += '\n';
    FILE * fp = fopen(path.c_str(), "wb");
    if (!fp) fail("cannot write " + path);
    const unsigned char magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char) (h.size() & 255), (unsigned char) (h.size() >> 8)};
    fwrite(magic, 1, 10, fp);
    fwrite(h.data(), 1, h.size(), fp);
    size_t n = 1;
    for (auto d : shape) n *= (size_t) d;
    fwrite(data, 4, n, fp);
    fclose(fp);
}

inline void npy_save(const std::string & path, const std::vector<float> & v, const std::vector<int64_t> & shape) {
    npy_save_raw(path, v.data(), "<f4", shape);
}

inline void npy_save(const std::string & path, const std::vector<int32_t> & v, const std::vector<int64_t> & shape) {
    npy_save_raw(path, v.data(), "<i4", shape);
}


// f(0) .. f(n-1) on up to 8 threads; each index is computed by one thread exactly as a plain loop would
template <typename F>
inline void parallel_for(int n, F && f) {
    const unsigned hc = std::thread::hardware_concurrency();
    const int nt = std::min(n, std::min(8, (int) (hc ? hc : 1)));
    if (nt <= 1) {
        for (int i = 0; i < n; i++) f(i);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; t++) th.emplace_back([&f, n, nt, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto & x : th) x.join();
}

}  // namespace tev
