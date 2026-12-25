// fork: CPU_REPACK for the base-3 grid types T3_2, T3_4, U9_2 and U27_1.
//
// Layout. Rows are taken 16 at a time. A 16-row group holds, for each 128-weight sub-block of its rows in order, the
// 16 rows' scales (T3_2 / T3_4 / U9_2: the grid codes k, 16 bytes; U27_1: the fp16 d, 32 bytes) and then each base-3
// part of the sub-block (T3: one, U9_2: a, b, U27_1: a, b, c) as 416 bytes:
//   qh   32 bytes  row r at 2r: the part's eight qh trits, re-encoded chunk-major as two 4-trit bytes; digit c of the
//                  first byte is weight 32c + 30, of the second weight 32c + 31
//   then for each chunk c = 0..3 of 32 weights:
//   quad 64 bytes  row r at 4r: qs[4c..4c+3], whose digit n is weight 32c + 4n + i (i the byte)
//   pair 32 bytes  row r at 2r: qs[16+2c], qs[17+2c], digit n < 4 is weight 32c + 20 + n / 32c + 24 + n, digit 4 is
//                  32c + 28 / 32c + 29
// A group is 16 times the bytes of a row and every row keeps its scale and trits, so the tensor keeps its size and
// strides (an expert of a 3-d tensor starts where it did).
//
// Kernels (AVX-512 VNNI, or AVX2 with FMA and F16C). The activations are the Q8_0 blocks the vec_dot path uses (same
// quantize_row_q8_0), rearranged per 32-chunk (act_chunk); every integer chunk sum equals the vec_dot's. A digit of byte b is d_n = ((3^n b mod 256) * 3) >> 8.
//   quads: with x_n = 3^n b mod 256, 256 d_n = 3 x_n - x_{n+1}, so sum_n d_n y_n = (3 sum_{n<5} x_n y_n -
//          sum_{n=1..5} x_n y_{n-1}) / 256: x_{n+1} is two byte adds, and both sums are vpdpbusd of the bytes against
//          4 contiguous activation bytes, 16 rows a lane
//   pairs, qh: 16-bit lanes, x << 8 times 3 per digit, the digit by vpmulhuw(x, 3), vpdpwssd against two activations
// The float part: per chunk the integer sum times the Q8_0 scale, summed over the sub-block's chunks, times the row's
// sub-block scale (the generic's order, as vec_dot).
// From a few columns on (DIGIT_MIN) a sub-block is instead decoded once to code bytes, 16 rows by 4 weights a vector,
// and each column costs 8 vpdpbusd a chunk (group_dot_digits): the same integer sums and float order.
// AVX2 always takes the digit form (group_dot_n of the AVX2 section), with vpmaddubsw (vpdpbusd with AVX-VNNI).

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"
#include "repack.h"
#include "repack-fork.h"

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_512 1
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_AVX2 1
#include <immintrin.h>
#endif

#if defined(GGML_FORK_REPACK)

extern "C" {
void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
extern const float ggml_cpu_t3_2_grid[256];
}

namespace ggml::cpu::repack_fork {

static constexpr int ROWS       = 16;
static constexpr int SUB        = 128;  // weights of a sub-block
static constexpr int PART_BYTES = 416;  // one base-3 part of a sub-block, 16 rows

// a 32-weight chunk of one activation column, from its Q8_0 block
struct act_chunk {
    int32_t y4[5];    // y[4n .. 4n+3] (the quads' activations), n = 0..4
    int32_t p[6];     // int16 pairs: the pair slot's digits 0..4 ((y[20+n], y[24+n]), then (y[28], y[29])), qh (y[30], y[31])
    int32_t ysum;     // sum of y[0..31]
    float   d;        // the Q8_0 scale
    int32_t yh[3];    // the digit form's weights 20 .. 31: (20, 24, 21, 25), (22, 26, 23, 27), (28 .. 31)
};
static_assert(sizeof(act_chunk) == 64, "act_chunk is a cache line");

static inline int32_t pk16(int lo, int hi) {
    return (int32_t) ((uint32_t) (uint16_t) (int16_t) lo | ((uint32_t) (uint16_t) (int16_t) hi << 16));
}

static void act_row(const float * x, act_chunk * a, int64_t K) {
    for (int64_t g = 0; g < K/QK8_0; g++) {
        block_q8_0 b;
        quantize_row_q8_0(x + g*QK8_0, &b, QK8_0);
        act_chunk & c = a[g];
        const int8_t * y = b.qs;
        memcpy(c.y4, y, sizeof(c.y4));
        for (int n = 0; n < 4; n++) {
            c.p[n] = pk16(y[20 + n], y[24 + n]);
        }
        c.p[4] = pk16(y[28], y[29]);
        c.p[5] = pk16(y[30], y[31]);
        int s = 0;
        for (int i = 0; i < QK8_0; i++) {
            s += y[i];
        }
        c.ysum = s;
        c.d    = GGML_CPU_FP16_TO_FP32(b.d);
        static constexpr int yh_order[12] = {20, 24, 21, 25, 22, 26, 23, 27, 28, 29, 30, 31};
        int8_t yh[12];
        for (int i = 0; i < 12; i++) {
            yh[i] = y[yh_order[i]];
        }
        memcpy(c.yh, yh, sizeof(c.yh));
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// the source layout of a sub-block

struct type_desc {
    ggml_type type;
    int       nparts;
    bool      fp16_scale;
};

struct sub_src {
    const uint8_t * qs[3];
    const uint8_t * qh[3];
    const uint8_t * scale;  // the k byte, or the fp16 d
};

static void get_sub(ggml_type type, const uint8_t * row, int64_t s, sub_src & o) {
    switch (type) {
        case GGML_TYPE_T3_2: {
            const uint8_t * blk = row + (s/4)*sizeof(block_t3_2);
            const int j = (int) (s % 4);
            o.scale = blk + offsetof(block_t3_2, k) + j;
            o.qh[0] = blk + offsetof(block_t3_2, qh) + 2*j;
            o.qs[0] = blk + offsetof(block_t3_2, qs) + 24*j;
        } break;
        case GGML_TYPE_T3_4: {
            const uint8_t * blk = row + (s/2)*sizeof(block_t3_4);
            const int j = (int) (s % 2);
            o.scale = blk + offsetof(block_t3_4, k) + j;
            o.qh[0] = blk + offsetof(block_t3_4, qh) + 2*j;
            o.qs[0] = blk + offsetof(block_t3_4, qs) + 24*j;
        } break;
        case GGML_TYPE_U9_2: {
            const uint8_t * blk = row + (s/2)*sizeof(block_u9_2);
            const int j = (int) (s % 2);
            const uint8_t * sub = blk + offsetof(block_u9_2, s) + j*sizeof(block_u9_2_sub);
            o.scale = blk + offsetof(block_u9_2, k) + j;
            o.qh[0] = sub + offsetof(block_u9_2_sub, qha);
            o.qs[0] = sub + offsetof(block_u9_2_sub, qsa);
            o.qh[1] = sub + offsetof(block_u9_2_sub, qhb);
            o.qs[1] = sub + offsetof(block_u9_2_sub, qsb);
        } break;
        case GGML_TYPE_U27_1: {
            const uint8_t * blk = row + s*sizeof(block_u27_1);
            o.scale = blk + offsetof(block_u27_1, d);
            o.qh[0] = blk + offsetof(block_u27_1, qha);
            o.qs[0] = blk + offsetof(block_u27_1, qsa);
            o.qh[1] = blk + offsetof(block_u27_1, qhb);
            o.qs[1] = blk + offsetof(block_u27_1, qsb);
            o.qh[2] = blk + offsetof(block_u27_1, qhc);
            o.qs[2] = blk + offsetof(block_u27_1, qsc);
        } break;
        default:
            GGML_ABORT("fork repack: unexpected type");
    }
}

static int trit_digit(int b, int n) {
    static const int pw[5] = {1, 3, 9, 27, 81};
    return (((b * pw[n]) & 0xFF) * 3) >> 8;
}

// a 4-trit byte holding digits t[0..3] (digit 0 most significant), as the format stores it
static uint8_t trit_enc4(const int t[4]) {
    const int q = t[0]*27 + t[1]*9 + t[2]*3 + t[3];
    return (uint8_t) ((256*q + 80) / 81);
}

// (qh[0] | qh[1] << 8) -> the chunk-major pair (first | second << 8); every byte value decodes as the kernels decode it
static const uint16_t * qh_lut() {
    static const std::vector<uint16_t> lut = [] {
        std::vector<uint16_t> l(65536);
        for (int v = 0; v < 65536; v++) {
            int t[4][2];
            for (int h = 0; h < 2; h++) {
                const int b = (v >> (8*h)) & 0xFF;
                for (int d = 0; d < 4; d++) {
                    t[2*h + d/2][d % 2] = trit_digit(b, d);
                }
            }
            const int a[4] = {t[0][0], t[1][0], t[2][0], t[3][0]};
            const int e[4] = {t[0][1], t[1][1], t[2][1], t[3][1]};
            l[v] = (uint16_t) (trit_enc4(a) | (trit_enc4(e) << 8));
        }
        // the re-encoding keeps every digit
        for (int q = 0; q < 81; q++) {
            const int t[4] = {q/27, (q/9) % 3, (q/3) % 3, q % 3};
            const uint8_t b = trit_enc4(t);
            for (int d = 0; d < 4; d++) {
                GGML_ASSERT(trit_digit(b, d) == t[d]);
            }
        }
        return l;
    }();
    return lut.data();
}

static int repack_tensor(const type_desc & td, ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(data_size == ggml_nbytes(t));
    const int64_t K     = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const int64_t nsub  = K / SUB;
    const size_t  rsz   = ggml_row_size(t->type, K);
    const size_t  scale_bytes = td.fp16_scale ? 2*ROWS : ROWS;
    const size_t  sb_bytes    = scale_bytes + td.nparts*PART_BYTES;
    GGML_ASSERT(K % SUB == 0 && nrows % ROWS == 0);
    GGML_ASSERT((size_t) nsub*sb_bytes == ROWS*rsz);

    const uint16_t * lut = qh_lut();
    const uint8_t * src = (const uint8_t *) data;
    uint8_t * dst = (uint8_t *) t->data;
    const int64_t ngroup = nrows/ROWS;
    // groups are independent: split them over threads (an expert tensor is ~1 GB; one thread does ~1.5 GB/s)
    const int64_t nth = std::max<int64_t>(1, std::min<int64_t>({ (int64_t) std::thread::hardware_concurrency()/2,
                                                                  (int64_t) 16, ngroup/64 }));
    auto work = [&](int64_t g0, int64_t g1) {
        std::vector<uint8_t> tmp(ROWS*rsz);
        for (int64_t g = g0; g < g1; g++) {
            // the group's rows may alias its destination (data == t->data is allowed): work from a copy
            memcpy(tmp.data(), src + g*ROWS*rsz, ROWS*rsz);
            uint8_t * gd = dst + g*ROWS*rsz;
            for (int64_t s = 0; s < nsub; s++) {
                uint8_t * sb = gd + s*sb_bytes;
                for (int r = 0; r < ROWS; r++) {
                    sub_src ss;
                    get_sub(t->type, tmp.data() + r*rsz, s, ss);
                    if (td.fp16_scale) {
                        memcpy(sb + 2*r, ss.scale, 2);
                    } else {
                        sb[r] = ss.scale[0];
                    }
                    for (int p = 0; p < td.nparts; p++) {
                        uint8_t * pd = sb + scale_bytes + p*PART_BYTES;
                        const uint8_t * qs = ss.qs[p];
                        const uint16_t qh = lut[ss.qh[p][0] | (ss.qh[p][1] << 8)];
                        pd[2*r]     = (uint8_t) (qh & 0xFF);
                        pd[2*r + 1] = (uint8_t) (qh >> 8);
                        for (int c = 0; c < 4; c++) {
                            uint8_t * quad = pd + 32 + 96*c;
                            uint8_t * pair = quad + 64;
                            memcpy(quad + 4*r, qs + 4*c, 4);
                            pair[2*r]     = qs[16 + 2*c];
                            pair[2*r + 1] = qs[17 + 2*c];
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int64_t i = 1; i < nth; i++) {
        threads.emplace_back(work, (i*ngroup)/nth, ((i + 1)*ngroup)/nth);
    }
    work(0, ngroup/nth);
    for (auto & th : threads) {
        th.join();
    }
    return 0;
}

// ----------------------------------------------------------------------------------------------------------------------
// kernels: NC activation columns against one 16-row group

#if defined(GGML_FORK_REPACK_512)

// 3^c << 8: digit c of a qh byte
static const int16_t k_qh_mul[4] = {256, 768, 2304, 6912};

// out[j][0..15] = the 16 rows' dot products with column j
template <int NPARTS, bool FP16_SCALE, int NC>
static void group_dot(const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr size_t SB_BYTES    = SCALE_BYTES + NPARTS*PART_BYTES;
    // code = sum_p mult[p] digit_p - offset
    constexpr int mult[3] = { NPARTS == 1 ? 1 : NPARTS == 2 ? 3 : 9, NPARTS == 2 ? 1 : 3, 1 };
    constexpr int offset  = NPARTS == 1 ? 1 : NPARTS == 2 ? 4 : 13;

    const __m512i three16 = _mm512_set1_epi16(3);
    __m512 rowacc[NC];
    for (int j = 0; j < NC; j++) {
        rowacc[j] = _mm512_setzero_ps();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m512 D;
        if constexpr (FP16_SCALE) {
            D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) sb));
        } else {
            D = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) sb)), ggml_cpu_t3_2_grid, 4);
        }
        __m512 fsum[NC];
        for (int j = 0; j < NC; j++) {
            fsum[j] = _mm512_setzero_ps();
        }
        for (int c = 0; c < 4; c++) {
            __m512i tot[NC];
            for (int j = 0; j < NC; j++) {
                tot[j] = _mm512_set1_epi32(-offset*act[j][4*s + c].ysum);
            }
            for (int p = 0; p < NPARTS; p++) {
                const uint8_t * pd = sb + SCALE_BYTES + p*PART_BYTES;
                const uint8_t * quad = pd + 32 + 96*c;
                // quads: x_n = 3^n b (mod 256), n = 0..5
                __m512i x[6];
                x[0] = _mm512_loadu_si512((const void *) quad);
                for (int n = 1; n < 6; n++) {
                    x[n] = _mm512_add_epi8(x[n - 1], _mm512_add_epi8(x[n - 1], x[n - 1]));
                }
                // pairs: digits 0..4; qh: digit c
                __m512i dp[5];
                __m512i xp = _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) (quad + 64))), 8);
                for (int n = 0; n < 5; n++) {
                    dp[n] = _mm512_mulhi_epu16(xp, three16);
                    if (n < 4) {
                        xp = _mm512_add_epi16(xp, _mm512_add_epi16(xp, xp));
                    }
                }
                const __m512i bqh = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) pd));
                const __m512i dq  = _mm512_mulhi_epu16(_mm512_mullo_epi16(bqh, _mm512_set1_epi16(k_qh_mul[c])), three16);
                for (int j = 0; j < NC; j++) {
                    const act_chunk & a = act[j][4*s + c];
                    __m512i A = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x[0], _mm512_set1_epi32(a.y4[0]));
                    __m512i B = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x[1], _mm512_set1_epi32(a.y4[0]));
                    __m512i P = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dq, _mm512_set1_epi32(a.p[5]));
                    for (int n = 1; n < 5; n++) {
                        A = _mm512_dpbusd_epi32(A, x[n], _mm512_set1_epi32(a.y4[n]));
                        B = _mm512_dpbusd_epi32(B, x[n + 1], _mm512_set1_epi32(a.y4[n]));
                    }
                    for (int n = 0; n < 5; n++) {
                        P = _mm512_dpwssd_epi32(P, dp[n], _mm512_set1_epi32(a.p[n]));
                    }
                    // (3 A - B) is a multiple of 256: the quads' digit sum
                    __m512i S = _mm512_add_epi32(_mm512_srai_epi32(_mm512_sub_epi32(_mm512_add_epi32(A, _mm512_add_epi32(A, A)), B), 8), P);
                    if (mult[p] == 3) {
                        S = _mm512_add_epi32(S, _mm512_add_epi32(S, S));
                    } else if (mult[p] == 9) {
                        S = _mm512_add_epi32(S, _mm512_slli_epi32(S, 3));
                    }
                    tot[j] = _mm512_add_epi32(tot[j], S);
                }
            }
            for (int j = 0; j < NC; j++) {
                fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tot[j]), _mm512_set1_ps(act[j][4*s + c].d), fsum[j]);
            }
        }
        for (int j = 0; j < NC; j++) {
            rowacc[j] = _mm512_fmadd_ps(fsum[j], D, rowacc[j]);
        }
    }
    for (int j = 0; j < NC; j++) {
        _mm512_storeu_ps(out[j], rowacc[j]);
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// digit form, for many columns: a sub-block is decoded once to its codes plus the offset as bytes, then every column is
// 8 vpdpbusd a chunk. W[c][q] lane r holds row r's weights 32c + 4q .. 32c + 4q + 3 for q < 5, then (20, 24, 21, 25),
// (22, 26, 23, 27), (28 .. 31) (act_chunk::yh). Every digit is (x >= 86) + (x >= 171) = (3 x) >> 8 of x = 3^n b mod 256
// in bytes, added in times the part's multiplier; pair and qh bytes of two chunks share a vector, and their (digit,
// digit) words are put side by side with vpermt2w. The integer chunk sums and the float order are group_dot's.

// acc += m * digit 0 of every byte of x
static inline __m512i add_digit(__m512i acc, __m512i x, __m512i m) {
    acc = _mm512_mask_add_epi8(acc, _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8((char) 86)), acc, m);
    return _mm512_mask_add_epi8(acc, _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8((char) 171)), acc, m);
}

static inline __m512i times3(__m512i x) {
    return _mm512_add_epi8(x, _mm512_add_epi8(x, x));
}

// dword r of chunk h of a two-chunk vector pair: word 16h + r of the first source, then of the second
struct pair_gather_idx {
    alignas(64) uint16_t v[2][32];
    constexpr pair_gather_idx() : v{} {
        for (int h = 0; h < 2; h++) {
            for (int r = 0; r < 16; r++) {
                v[h][2*r]     = (uint16_t) (16*h + r);
                v[h][2*r + 1] = (uint16_t) (32 + 16*h + r);
            }
        }
    }
};
static constexpr pair_gather_idx k_pair_gather;

template <int NPARTS, bool FP16_SCALE>
static void decode_sub(const uint8_t * sb, __m512i W[4][8]) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr int mult[3] = { NPARTS == 1 ? 1 : NPARTS == 2 ? 3 : 9, NPARTS == 2 ? 1 : 3, 1 };
    const __mmask64 upper = 0xFFFFFFFF00000000ull;

    // D[k][n]: digit n of the pair bytes of chunks 2k (low 32 bytes) and 2k+1; DQ[k]: their qh digits
    __m512i D[2][5];
    __m512i DQ[2];
    for (int k = 0; k < 2; k++) {
        DQ[k] = _mm512_setzero_si512();
        for (int n = 0; n < 5; n++) {
            D[k][n] = _mm512_setzero_si512();
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int n = 0; n < 5; n++) {
            W[c][n] = _mm512_setzero_si512();
        }
    }
    for (int p = 0; p < NPARTS; p++) {
        const uint8_t * pd = sb + SCALE_BYTES + p*PART_BYTES;
        const __m512i   m  = _mm512_set1_epi8((char) mult[p]);
        for (int c = 0; c < 4; c++) {
            __m512i x = _mm512_loadu_si512((const void *) (pd + 32 + 96*c));
            for (int n = 0; n < 5; n++) {
                W[c][n] = add_digit(W[c][n], x, m);
                if (n < 4) {
                    x = times3(x);
                }
            }
        }
        for (int k = 0; k < 2; k++) {
            __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (pd + 32 + 96*(2*k) + 64))),
                                           _mm256_loadu_si256((const __m256i *) (pd + 32 + 96*(2*k + 1) + 64)), 1);
            for (int n = 0; n < 5; n++) {
                D[k][n] = add_digit(D[k][n], x, m);
                if (n < 4) {
                    x = times3(x);
                }
            }
        }
        // qh (one 4-trit pair a row for all chunks): digit c for chunk c, so (qh, 3 qh), then (9 qh, 27 qh)
        const __m256i q = _mm256_loadu_si256((const __m256i *) pd);
        __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(q), q, 1);
        x = _mm512_mask_add_epi8(x, upper, x, _mm512_add_epi8(x, x));
        DQ[0] = add_digit(DQ[0], x, m);
        DQ[1] = add_digit(DQ[1], times3(times3(x)), m);
    }
    for (int c = 0; c < 4; c++) {
        const int     k  = c >> 1;
        const __m512i ix = _mm512_load_si512((const void *) k_pair_gather.v[c & 1]);
        W[c][5] = _mm512_permutex2var_epi16(D[k][0], ix, D[k][1]);
        W[c][6] = _mm512_permutex2var_epi16(D[k][2], ix, D[k][3]);
        W[c][7] = _mm512_permutex2var_epi16(D[k][4], ix, DQ[k]);
    }
}

// NT columns against a decoded sub-block s: out[j] += (sum over chunks of sumi * d8) * D
template <int NT>
static void digit_tile(const __m512i W[4][8], int offset, const act_chunk * const * act, int64_t s, __m512 D, float * const * out) {
    __m512 fsum[NT];
    for (int j = 0; j < NT; j++) {
        fsum[j] = _mm512_setzero_ps();
    }
    for (int c = 0; c < 4; c++) {
        __m512i tot[NT];
        for (int j = 0; j < NT; j++) {
            tot[j] = _mm512_set1_epi32(-offset*act[j][4*s + c].ysum);
        }
        for (int q = 0; q < 8; q++) {
            const __m512i w = W[c][q];
            for (int j = 0; j < NT; j++) {
                const act_chunk & a = act[j][4*s + c];
                tot[j] = _mm512_dpbusd_epi32(tot[j], w, _mm512_set1_epi32(q < 5 ? a.y4[q] : a.yh[q - 5]));
            }
        }
        for (int j = 0; j < NT; j++) {
            fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tot[j]), _mm512_set1_ps(act[j][4*s + c].d), fsum[j]);
        }
    }
    for (int j = 0; j < NT; j++) {
        _mm512_storeu_ps(out[j], _mm512_fmadd_ps(fsum[j], D, _mm512_loadu_ps(out[j])));
    }
}

typedef void (*digit_tile_fn)(const __m512i W[4][8], int, const act_chunk * const *, int64_t, __m512, float * const *);

static constexpr int DIGIT_TILE  = 8;
static constexpr int DIGIT_BLOCK = 64;  // columns sharing one decode of the group (their activations stay in L2)

template <int NPARTS, bool FP16_SCALE>
static void group_dot_digits(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr size_t SB_BYTES    = SCALE_BYTES + NPARTS*PART_BYTES;
    constexpr int offset = NPARTS == 1 ? 1 : NPARTS == 2 ? 4 : 13;
    static const digit_tile_fn fns[DIGIT_TILE] = {
        digit_tile<1>, digit_tile<2>, digit_tile<3>, digit_tile<4>,
        digit_tile<5>, digit_tile<6>, digit_tile<7>, digit_tile<8>,
    };
    alignas(64) __m512i W[4][8];
    for (int j = 0; j < nc; j++) {
        _mm512_storeu_ps(out[j], _mm512_setzero_ps());
    }
    for (int jb = 0; jb < nc; jb += DIGIT_BLOCK) {
        const int je = std::min(nc, jb + DIGIT_BLOCK);
        for (int64_t s = 0; s < nsub; s++) {
            const uint8_t * sb = grp + s*SB_BYTES;
            __m512 D;
            if constexpr (FP16_SCALE) {
                D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) sb));
            } else {
                D = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) sb)), ggml_cpu_t3_2_grid, 4);
            }
            decode_sub<NPARTS, FP16_SCALE>(sb, W);
            for (int j0 = jb; j0 < je; j0 += DIGIT_TILE) {
                const int n = std::min(DIGIT_TILE, je - j0);
                fns[n - 1](W, offset, act + j0, s, D, out + j0);
            }
        }
    }
}

typedef void (*group_dot_fn)(const uint8_t *, int64_t, const act_chunk * const *, float * const *);

// columns at which the digit form takes over (measured: the decode costs about one column of group_dot, a digit
// column about half of one for T3, a quarter for U9_2)
static constexpr int DIGIT_MIN[3] = {4, 3, 3};

template <int NPARTS, bool FP16_SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    static const group_dot_fn fns[4] = {
        group_dot<NPARTS, FP16_SCALE, 1>, group_dot<NPARTS, FP16_SCALE, 2>,
        group_dot<NPARTS, FP16_SCALE, 3>, group_dot<NPARTS, FP16_SCALE, 4>,
    };
    if (nc >= DIGIT_MIN[NPARTS - 1]) {
        group_dot_digits<NPARTS, FP16_SCALE>(nc, grp, nsub, act, out);
        return;
    }
    for (int j0 = 0; j0 < nc; j0 += 4) {
        const int n = nc - j0 < 4 ? nc - j0 : 4;
        fns[n - 1](grp, nsub, act + j0, out + j0);
    }
}

#else  // GGML_FORK_REPACK_AVX2

// AVX2: always the digit form (without VNNI, vpmaddubsw would saturate on group_dot's full bytes; on codes of at most
// 26 it cannot). A 16-row vector is two ymm row halves, rows 0-3 and 8-11 (half 0), 4-7 and 12-15 (half 1): what
// vpunpck{l,h}wd make of a vector of the 16 rows' (digit, digit) words. Digits as in the AVX-512 decode, on bytes
// biased by 128 (x ^ 128 = x - 128 as int8; 3^n stays odd, so 3 (x ^ 128) = 3 x ^ 128 (mod 256)) for signed compares.
// Code vectors as the AVX-512 digit form's (act_chunk::yh); the integer chunk sums and the float order are its too.

static inline __m256i add_digit2(__m256i acc, __m256i xb, int m) {
    // x >= 86, x >= 171
    const __m256i m1 = _mm256_cmpgt_epi8(xb, _mm256_set1_epi8(-43));
    const __m256i m2 = _mm256_cmpgt_epi8(xb, _mm256_set1_epi8(42));
    if (m == 1) {
        return _mm256_sub_epi8(_mm256_sub_epi8(acc, m1), m2);
    }
    const __m256i mv = _mm256_set1_epi8((char) m);
    return _mm256_add_epi8(acc, _mm256_add_epi8(_mm256_and_si256(m1, mv), _mm256_and_si256(m2, mv)));
}

static inline __m256i times3_2(__m256i x) {
    return _mm256_add_epi8(x, _mm256_add_epi8(x, x));
}

// row half h of 16 rows of 4 bytes: rows 4h .. 4h+3, then 8+4h .. 11+4h
static inline __m256i load_half(const uint8_t * p, int h) {
    return _mm256_loadu2_m128i((const __m128i *) (p + 32 + 16*h), (const __m128i *) (p + 16*h));
}

// chunk c of a sub-block, as 8 code vectors of two row halves
template <int NPARTS, bool FP16_SCALE>
static inline void decode_chunk2(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr int mult[3] = { NPARTS == 1 ? 1 : NPARTS == 2 ? 3 : 9, NPARTS == 2 ? 1 : 3, 1 };
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    {
        __m256i D[5];
        __m256i DQ = _mm256_setzero_si256();
        for (int n = 0; n < 5; n++) {
            D[n] = _mm256_setzero_si256();
            Wc[n][0] = _mm256_setzero_si256();
            Wc[n][1] = _mm256_setzero_si256();
        }
        for (int p = 0; p < NPARTS; p++) {
            const uint8_t * pd   = sb + SCALE_BYTES + p*PART_BYTES;
            const uint8_t * quad = pd + 32 + 96*c;
            for (int h = 0; h < 2; h++) {
                __m256i x = _mm256_xor_si256(load_half(quad, h), k80);
                for (int n = 0; n < 5; n++) {
                    Wc[n][h] = add_digit2(Wc[n][h], x, mult[p]);
                    if (n < 4) {
                        x = times3_2(x);
                    }
                }
            }
            __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (quad + 64)), k80);
            for (int n = 0; n < 5; n++) {
                D[n] = add_digit2(D[n], x, mult[p]);
                if (n < 4) {
                    x = times3_2(x);
                }
            }
            // qh: digit c
            __m256i q = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) pd), k80);
            for (int i = 0; i < c; i++) {
                q = times3_2(q);
            }
            DQ = add_digit2(DQ, q, mult[p]);
        }
        Wc[5][0] = _mm256_unpacklo_epi16(D[0], D[1]);
        Wc[5][1] = _mm256_unpackhi_epi16(D[0], D[1]);
        Wc[6][0] = _mm256_unpacklo_epi16(D[2], D[3]);
        Wc[6][1] = _mm256_unpackhi_epi16(D[2], D[3]);
        Wc[7][0] = _mm256_unpacklo_epi16(D[4], DQ);
        Wc[7][1] = _mm256_unpackhi_epi16(D[4], DQ);
    }
}

template <int NPARTS, bool FP16_SCALE>
static void decode_sub2(const uint8_t * sb, __m256i W[4][8][2]) {
    for (int c = 0; c < 4; c++) {
        decode_chunk2<NPARTS, FP16_SCALE>(sb, c, W[c]);
    }
}

// the 16 rows' sub-block scales, as the two row halves
template <bool FP16_SCALE>
static inline void sub_scales2(const uint8_t * sb, __m256 D[2]) {
    for (int h = 0; h < 2; h++) {
        if constexpr (FP16_SCALE) {
            int64_t lo, hi;
            memcpy(&lo, sb + 8*h, 8);
            memcpy(&hi, sb + 16 + 8*h, 8);
            D[h] = _mm256_cvtph_ps(_mm_set_epi64x(hi, lo));
        } else {
            int32_t lo, hi;
            memcpy(&lo, sb + 4*h, 4);
            memcpy(&hi, sb + 8 + 4*h, 4);
            D[h] = _mm256_i32gather_ps(ggml_cpu_t3_2_grid, _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, hi, lo)), 4);
        }
    }
}

// tot[j][h] = the integer sums of chunk vectors Wc against NT columns' chunks a[j]
template <int NT, int NPARTS>
static inline void chunk_dot2(const __m256i Wc[8][2], const act_chunk * const * a, int offset, __m256i tot[NT][2]) {
    for (int j = 0; j < NT; j++) {
        tot[j][0] = tot[j][1] = _mm256_set1_epi32(-offset*a[j]->ysum);
    }
#if defined(__AVXVNNI__)
    for (int q = 0; q < 8; q++) {
        for (int j = 0; j < NT; j++) {
            const __m256i yb = _mm256_set1_epi32(q < 5 ? a[j]->y4[q] : a[j]->yh[q - 5]);
            for (int h = 0; h < 2; h++) {
                tot[j][h] = _mm256_dpbusd_avx_epi32(tot[j][h], Wc[q][h], yb);
            }
        }
    }
#else
    // int16 sums of G vpmaddubsw stay below 2^15: |y| <= 127, codes <= 2, 8, 26
    constexpr int G = NPARTS == 3 ? 4 : 8;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int q0 = 0; q0 < 8; q0 += G) {
        __m256i s16[NT][2];
        for (int j = 0; j < NT; j++) {
            s16[j][0] = s16[j][1] = _mm256_setzero_si256();
        }
        for (int q = q0; q < q0 + G; q++) {
            for (int j = 0; j < NT; j++) {
                const __m256i yb = _mm256_set1_epi32(q < 5 ? a[j]->y4[q] : a[j]->yh[q - 5]);
                for (int h = 0; h < 2; h++) {
                    s16[j][h] = _mm256_add_epi16(s16[j][h], _mm256_maddubs_epi16(Wc[q][h], yb));
                }
            }
        }
        for (int j = 0; j < NT; j++) {
            for (int h = 0; h < 2; h++) {
                tot[j][h] = _mm256_add_epi32(tot[j][h], _mm256_madd_epi16(s16[j][h], ones));
            }
        }
    }
#endif
}

// NT columns against a decoded sub-block s: out[j] (row halves) += (sum over chunks of sumi * d8) * D
template <int NT, int NPARTS>
static void digit_tile2(const __m256i W[4][8][2], int offset, const act_chunk * const * act, int64_t s, const __m256 D[2], float * const * out) {
    __m256 fsum[NT][2];
    for (int j = 0; j < NT; j++) {
        fsum[j][0] = fsum[j][1] = _mm256_setzero_ps();
    }
    for (int c = 0; c < 4; c++) {
        const act_chunk * a[NT];
        for (int j = 0; j < NT; j++) {
            a[j] = &act[j][4*s + c];
        }
        __m256i tot[NT][2];
        chunk_dot2<NT, NPARTS>(W[c], a, offset, tot);
        for (int j = 0; j < NT; j++) {
            const __m256 d8 = _mm256_set1_ps(a[j]->d);
            for (int h = 0; h < 2; h++) {
                fsum[j][h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j][h]), d8, fsum[j][h]);
            }
        }
    }
    for (int j = 0; j < NT; j++) {
        for (int h = 0; h < 2; h++) {
            _mm256_storeu_ps(out[j] + 8*h, _mm256_fmadd_ps(fsum[j][h], D[h], _mm256_loadu_ps(out[j] + 8*h)));
        }
    }
}

// one column (decode): each chunk decoded into registers and used at once
template <int NPARTS, bool FP16_SCALE>
static void group_dot1_2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr size_t SB_BYTES    = SCALE_BYTES + NPARTS*PART_BYTES;
    constexpr int offset = NPARTS == 1 ? 1 : NPARTS == 2 ? 4 : 13;
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m256 D[2];
        sub_scales2<FP16_SCALE>(sb, D);
        __m256 fsum[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int c = 0; c < 4; c++) {
            __m256i Wc[8][2];
            decode_chunk2<NPARTS, FP16_SCALE>(sb, c, Wc);
            const act_chunk * a = &act[4*s + c];
            __m256i tot[1][2];
            chunk_dot2<1, NPARTS>(Wc, &a, offset, tot);
            const __m256 d8 = _mm256_set1_ps(a->d);
            for (int h = 0; h < 2; h++) {
                fsum[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[0][h]), d8, fsum[h]);
            }
        }
        for (int h = 0; h < 2; h++) {
            acc[h] = _mm256_fmadd_ps(fsum[h], D[h], acc[h]);
        }
    }
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(acc[0], acc[1], 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(acc[0], acc[1], 0x31));
}

static constexpr int DIGIT_TILE2  = 2;
static constexpr int DIGIT_BLOCK2 = 64;

template <int NPARTS, bool FP16_SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = FP16_SCALE ? 2*ROWS : ROWS;
    constexpr size_t SB_BYTES    = SCALE_BYTES + NPARTS*PART_BYTES;
    constexpr int offset = NPARTS == 1 ? 1 : NPARTS == 2 ? 4 : 13;
    if (nc == 1) {
        group_dot1_2<NPARTS, FP16_SCALE>(grp, nsub, act[0], out[0]);
        return;
    }
    alignas(32) __m256i W[4][8][2];
    for (int j = 0; j < nc; j++) {
        _mm256_storeu_ps(out[j], _mm256_setzero_ps());
        _mm256_storeu_ps(out[j] + 8, _mm256_setzero_ps());
    }
    for (int jb = 0; jb < nc; jb += DIGIT_BLOCK2) {
        const int je = std::min(nc, jb + DIGIT_BLOCK2);
        for (int64_t s = 0; s < nsub; s++) {
            const uint8_t * sb = grp + s*SB_BYTES;
            __m256 D[2];
            sub_scales2<FP16_SCALE>(sb, D);
            decode_sub2<NPARTS, FP16_SCALE>(sb, W);
            int j0 = jb;
            for (; j0 + DIGIT_TILE2 <= je; j0 += DIGIT_TILE2) {
                digit_tile2<DIGIT_TILE2, NPARTS>(W, offset, act + j0, s, D, out + j0);
            }
            if (j0 < je) {
                digit_tile2<1, NPARTS>(W, offset, act + j0, s, D, out + j0);
            }
        }
    }
    // row halves -> rows
    for (int j = 0; j < nc; j++) {
        const __m256 h0 = _mm256_loadu_ps(out[j]);
        const __m256 h1 = _mm256_loadu_ps(out[j] + 8);
        _mm256_storeu_ps(out[j],     _mm256_permute2f128_ps(h0, h1, 0x20));
        _mm256_storeu_ps(out[j] + 8, _mm256_permute2f128_ps(h0, h1, 0x31));
    }
}

#endif  // GGML_FORK_REPACK_512

// ----------------------------------------------------------------------------------------------------------------------

template <int NPARTS, bool FP16_SCALE>
class tensor_traits : public ggml::cpu::repack::tensor_traits_base {
    const type_desc td;

  public:
    explicit tensor_traits(ggml_type type) : td{type, NPARTS, FP16_SCALE} {}

    static size_t act_row_size(int64_t K) { return (size_t) (K/QK8_0)*sizeof(act_chunk); }

    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        const ggml_tensor * src1 = op->src[1];
        const size_t act = act_row_size(src1->ne[0])*ggml_nrows(src1) + 64;
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                size = act;
                return true;
            case GGML_OP_MUL_MAT_ID: {
                const int64_t n_as = op->src[0]->ne[2];
                const int64_t ne12 = src1->ne[2];
                const int64_t n_ids = op->src[2]->ne[0];
                // per expert: a count, then (id, token) of each routed slot
                size = act + sizeof(int64_t)*n_as + sizeof(int32_t)*2*n_as*ne12*n_ids + 64;
                return true;
            }
            default:
                break;
        }
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                forward_mul_mat(params, op);
                return true;
            case GGML_OP_MUL_MAT_ID:
                forward_mul_mat_id(params, op);
                return true;
            default:
                break;
        }
        return false;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_16rows\n", __func__, t->name, ggml_type_name(t->type));
        return repack_tensor(td, t, data, data_size);
    }

  private:
    // the activations of every column of src1 (contiguous rows of floats), by the threads
    static act_chunk * convert_src1(ggml_compute_params * params, const ggml_tensor * src1) {
        act_chunk * act = (act_chunk *) GGML_PAD((uintptr_t) params->wdata, 64);
        const int64_t K = src1->ne[0];
        const int64_t ncols = ggml_nrows(src1);
        const int64_t nchunk = K/QK8_0;
        for (int64_t col = params->ith; col < ncols; col += params->nth) {
            const int64_t i11 = col % src1->ne[1];
            const int64_t i12 = (col / src1->ne[1]) % src1->ne[2];
            const int64_t i13 = col / (src1->ne[1]*src1->ne[2]);
            const float * x = (const float *) ((const char *) src1->data + i11*src1->nb[1] + i12*src1->nb[2] + i13*src1->nb[3]);
            act_row(x, act + col*nchunk, K);
        }
        return act;
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        GGML_ASSERT(src1->type == GGML_TYPE_F32 && nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(ne03 == 1 && ne13 == 1 && ne12 % ne02 == 0);

        act_chunk * act = convert_src1(params, src1);
        ggml_barrier(params->threadpool);

        const int64_t nchunk = ne00/QK8_0;
        const int64_t nsub   = ne00/SUB;
        const int64_t ngroup = ne01/ROWS;
        const int64_t r2     = ne12/ne02;
        const int64_t g0 = (params->ith*ngroup)/params->nth;
        const int64_t g1 = ((params->ith + 1)*ngroup)/params->nth;
        std::vector<const act_chunk *> acols(ne11);
        std::vector<float *> outs(ne11);
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const uint8_t * w = (const uint8_t *) src0->data + (i12/r2)*nb02;
            for (int64_t g = g0; g < g1; g++) {
                for (int64_t i11 = 0; i11 < ne11; i11++) {
                    acols[i11] = act + (i11 + i12*ne11)*nchunk;
                    outs[i11]  = (float *) ((char *) dst->data + i11*nb1 + i12*nb2) + g*ROWS;
                }
                group_dot_n<NPARTS, FP16_SCALE>((int) ne11, w + g*ROWS*nb01, nsub, acols.data(), outs.data());
            }
        }
    }

    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        GGML_ASSERT(src1->type == GGML_TYPE_F32 && nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(ne03 == 1 && ne13 == 1);

        const int64_t n_ids  = ids->ne[0];
        const int64_t n_as   = ne02;
        const int64_t nchunk = ne00/QK8_0;
        const int64_t nsub   = ne00/SUB;
        const int64_t ngroup = ne01/ROWS;

        act_chunk * act = convert_src1(params, src1);
        int64_t * counts = (int64_t *) GGML_PAD((uintptr_t) (act + ggml_nrows(src1)*nchunk), 64);
        int32_t * slots  = (int32_t *) (counts + n_as);  // [n_as][ne12*n_ids] of (id, token)
        const int64_t cap = ne12*n_ids;

        if (params->ith == 0) {
            memset(counts, 0, n_as*sizeof(int64_t));
            for (int64_t t = 0; t < ids->ne[1]; t++) {
                for (int64_t id = 0; id < n_ids; id++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
                    // every id < 0 skips the slot, as in the plain CPU product
                    GGML_ASSERT(e < n_as);
                    if (e < 0) {
                        memset((char *) dst->data + id*nb1 + t*nb2, 0, ne0*sizeof(float));
                        continue;
                    }
                    int32_t * sl = slots + 2*(e*cap + counts[e]);
                    sl[0] = (int32_t) id;
                    sl[1] = (int32_t) t;
                    counts[e]++;
                }
            }
        }
        ggml_barrier(params->threadpool);

        const int64_t g0 = (params->ith*ngroup)/params->nth;
        const int64_t g1 = ((params->ith + 1)*ngroup)/params->nth;
        std::vector<const act_chunk *> acols;
        std::vector<float *> outs;
        for (int64_t e = 0; e < n_as; e++) {
            const int64_t cnt = counts[e];
            if (cnt == 0 || g0 >= g1) {
                continue;
            }
            acols.resize(cnt);
            outs.resize(cnt);
            const uint8_t * w = (const uint8_t *) src0->data + e*nb02;
            for (int64_t g = g0; g < g1; g++) {
                for (int64_t k = 0; k < cnt; k++) {
                    const int32_t * sl = slots + 2*(e*cap + k);
                    const int64_t id = sl[0], t = sl[1];
                    acols[k] = act + ((id % ne11) + t*ne11)*nchunk;
                    outs[k]  = (float *) ((char *) dst->data + id*nb1 + t*nb2) + g*ROWS;
                }
                group_dot_n<NPARTS, FP16_SCALE>((int) cnt, w + g*ROWS*nb01, nsub, acols.data(), outs.data());
            }
        }
    }
};

}  // namespace ggml::cpu::repack_fork

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    using namespace ggml::cpu::repack_fork;
    static const tensor_traits<1, false> t3_2(GGML_TYPE_T3_2);
    static const tensor_traits<1, false> t3_4(GGML_TYPE_T3_4);
    static const tensor_traits<2, false> u9_2(GGML_TYPE_U9_2);
    static const tensor_traits<3, true>  u27_1(GGML_TYPE_U27_1);
    if (cur->ne[0] % SUB != 0 || cur->ne[1] % ROWS != 0) {
        return nullptr;
    }
    switch (cur->type) {
        case GGML_TYPE_T3_2:  return &t3_2;
        case GGML_TYPE_T3_4:  return &t3_4;
        case GGML_TYPE_U9_2:  return &u9_2;
        case GGML_TYPE_U27_1: return &u27_1;
        default:              return nullptr;
    }
}

#else

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    GGML_UNUSED(cur);
    return nullptr;
}

#endif
