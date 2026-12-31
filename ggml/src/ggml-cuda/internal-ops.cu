#include "common-context.cuh"
#include "common-launch.cuh"
#include "internal-ops.cuh"
#include "lastkv-cu.cuh"
#include "convert.cuh"

#include <cstring>
#include <cstdio>
#include <cstdlib>
#include "top-k-mask.cuh"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

// ---------------------------------------------------------------------------
// small reductions (blockDim must be a multiple of 32 and <= 1024)

static __device__ __forceinline__ float warp_reduce_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_reduce_max_f(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int warp_reduce_sum_i(int v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float block_reduce_sum_f(float v, float * shm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f(v);
    if (lane == 0) {
        shm[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) {
            s += shm[i];
        }
        shm[0] = s;
    }
    __syncthreads();
    return shm[0];
}

static __device__ __forceinline__ int block_reduce_sum_i(int v, int * shm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum_i(v);
    if (lane == 0) {
        shm[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        int s = 0;
        for (int i = 0; i < nw; ++i) {
            s += shm[i];
        }
        shm[0] = s;
    }
    __syncthreads();
    return shm[0];
}

// ---------------------------------------------------------------------------
// dst = a*x + y

static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

#define CUDA_QSA_TAIL_MASK_BLOCK_SIZE 512
#define CUDA_QSA_TAIL_MASK_MAX_KV     262144

template <typename T>
static __global__ void qsa_tail_mask_kernel(
        const T       * __restrict__ src_tail,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        const int32_t * __restrict__ bias_read_idxs,
        T             * __restrict__ dst_tail,
        const int32_t n_kv,
        const int64_t n_tail,
        const int64_t ne1,
        const int64_t n_top,
        const int64_t n_pick,
        const int64_t n_blk,
        const int64_t n_extra,
        const int64_t st1,  const int64_t st3,
        const int64_t sd1,  const int64_t sd3,
        const int64_t sk0,  const int64_t sk1,
        const int64_t ss0,  const int64_t ss1,
        const int64_t sb0,  const int64_t sb1,
        const int64_t se0,  const int64_t se1,
        const int64_t sbi0, const int64_t sbi1) {
    extern __shared__ uint32_t bits[];

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i3 = ir / ne1;

    const int n_words = (n_kv + 31) >> 5;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        bits[w] = 0u;
    }
    __syncthreads();

    const int32_t * top_k_row = top_k + ir * sk1;
    const int32_t * extra_row = extra + ir * se1;

    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra_row[(i - n_top) * se0];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score != nullptr && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
        }
    }
    __syncthreads();

    const T       * src_row  = src_tail       + i1 * st1 + i3 * st3;
    T             * dst_row  = dst_tail       + i1 * sd1 + i3 * sd3;
    const int32_t * bias_row = bias_read_idxs + ir * sbi1;
    const T         ninf     = ggml_cuda_cast<T>(-INFINITY);
    const int64_t   row_off  = ir * int64_t(n_kv);

    for (int64_t t = threadIdx.x; t < n_tail; t += blockDim.x) {
        const T v = src_row[t];
        if (!isfinite(ggml_cuda_cast<float>(v))) {
            dst_row[t] = ninf;
            continue;
        }
        const int64_t cell = int64_t(bias_row[t * sbi0]) - row_off;
        const bool keep = cell >= 0 && cell < n_kv && ((bits[cell >> 5] >> (cell & 31)) & 1u) != 0u;
        dst_row[t] = keep ? v : ninf;
    }
}

static bool ggml_cuda_internal_qsa_tail_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * src_tail       = op->src[0];
    const ggml_tensor * top_k          = op->src[1];
    const ggml_tensor * score          = op->src[2];
    const ggml_tensor * blocks         = op->src[3];
    const ggml_tensor * extra          = op->src[4];
    const ggml_tensor * bias_read_idxs = op->src[5];

    if (!src_tail || !top_k || !score || !blocks || !extra || !bias_read_idxs) {
        return false;
    }
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) ||
            src_tail->type != op->type ||
            src_tail->ne[2] != 1 || op->ne[2] != 1 ||
            !ggml_are_same_shape(src_tail, op) ||
            src_tail->nb[0] != ggml_type_size(op->type) ||
            op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }
    int32_t n_kv = 0;
    memcpy(&n_kv, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(n_kv));
    if (n_kv <= 0 || n_kv > CUDA_QSA_TAIL_MASK_MAX_KV) {
        return false;
    }
    const int64_t n_tokens = op->ne[1] * op->ne[3];
    return n_tokens > 0 &&
        top_k->type == GGML_TYPE_I32          && top_k->ne[1] == n_tokens          && top_k->ne[2] == 1          && top_k->ne[3] == 1 &&
        score->type == GGML_TYPE_F32          && score->ne[1] == n_tokens          && score->ne[2] == 1          && score->ne[3] == 1 &&
        blocks->type == GGML_TYPE_I32         && blocks->ne[1] == score->ne[0]     && blocks->ne[2] == 1         && blocks->ne[3] == 1 &&
        extra->type == GGML_TYPE_I32          && extra->ne[1] == n_tokens          && extra->ne[2] == 1          && extra->ne[3] == 1 &&
        bias_read_idxs->type == GGML_TYPE_I32 && bias_read_idxs->ne[0] == op->ne[0] &&
        bias_read_idxs->ne[1] == n_tokens     && bias_read_idxs->ne[2] == 1        && bias_read_idxs->ne[3] == 1;
}

template <typename T>
static void ggml_cuda_internal_qsa_tail_mask_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_tail       = dst->src[0];
    const ggml_tensor * top_k          = dst->src[1];
    const ggml_tensor * score          = dst->src[2];
    const ggml_tensor * blocks         = dst->src[3];
    const ggml_tensor * extra          = dst->src[4];
    const ggml_tensor * bias_read_idxs = dst->src[5];

    int32_t n_kv = 0;
    memcpy(&n_kv, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(n_kv));

    const int64_t n_tokens = dst->ne[1] * dst->ne[3];
    const size_t  ts       = sizeof(T);
    const size_t  si       = sizeof(int32_t);
    const size_t  sf       = sizeof(float);
    const size_t  smem     = size_t((n_kv + 31) >> 5) * sizeof(uint32_t);

    qsa_tail_mask_kernel<T><<<dim3((uint32_t) n_tokens, 1, 1), CUDA_QSA_TAIL_MASK_BLOCK_SIZE, smem, ctx.stream()>>>(
        (const T *) src_tail->data,
        (const int32_t *) top_k->data,
        (const float *) score->data,
        (const int32_t *) blocks->data,
        (const int32_t *) extra->data,
        (const int32_t *) bias_read_idxs->data,
        (T *) dst->data,
        n_kv,
        dst->ne[0],
        dst->ne[1],
        top_k->ne[0],
        blocks->ne[1],
        blocks->ne[0],
        extra->ne[0],
        src_tail->nb[1] / ts, src_tail->nb[3] / ts,
        dst->nb[1] / ts, dst->nb[3] / ts,
        top_k->nb[0] / si, top_k->nb[1] / si,
        score->nb[0] / sf, score->nb[1] / sf,
        blocks->nb[0] / si, blocks->nb[1] / si,
        extra->nb[0] / si, extra->nb[1] / si,
        bias_read_idxs->nb[0] / si, bias_read_idxs->nb[1] / si);
}

static void ggml_cuda_internal_qsa_tail_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            ggml_cuda_internal_qsa_tail_mask_launch<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_internal_qsa_tail_mask_launch<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

template <typename T>
static __global__ void qsa_body_mask_kernel(
        const T       * __restrict__ src_tail,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        const int32_t * __restrict__ bias_read_idxs,
        T             * __restrict__ dst,
        const int64_t n_kv,
        const int64_t n_tail,
        const int64_t ne1,
        const int64_t n_top,
        const int64_t n_pick,
        const int64_t n_blk,
        const int64_t n_extra,
        const int64_t st1,  const int64_t st3,
        const int64_t sd1,
        const int64_t sk0,  const int64_t sk1,
        const int64_t ss0,  const int64_t ss1,
        const int64_t sb0,  const int64_t sb1,
        const int64_t se0,  const int64_t se1,
        const int64_t sbi0, const int64_t sbi1,
        const bool vec) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i3 = ir / ne1;

    T * dst_row = dst + ir * sd1;
    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    const T zero = ggml_cuda_cast<T>(0.0f);

    if (vec) {
        constexpr int nv = sizeof(int4) / sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv / nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    const int32_t * top_k_row = top_k + ir * sk1;
    const int32_t * extra_row = extra + ir * se1;
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra_row[(i - n_top) * se0];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = zero;
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score != nullptr && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = zero;
            }
        }
    }

    __syncthreads();

    const T       * src_row  = src_tail       + i1 * st1 + i3 * st3;
    const int32_t * bias_row = bias_read_idxs + ir * sbi1;
    const int64_t   row_off  = ir * n_kv;
    for (int64_t t = threadIdx.x; t < n_tail; t += blockDim.x) {
        const T v = src_row[t];
        if (!isfinite(ggml_cuda_cast<float>(v))) {
            continue;
        }
        const int64_t cell = int64_t(bias_row[t * sbi0]) - row_off;
        if (cell >= 0 && cell < n_kv) {
            dst_row[cell] = ninf;
        }
    }
}

static bool ggml_cuda_internal_qsa_body_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * src_tail       = op->src[0];
    const ggml_tensor * top_k          = op->src[1];
    const ggml_tensor * score          = op->src[2];
    const ggml_tensor * blocks         = op->src[3];
    const ggml_tensor * extra          = op->src[4];
    const ggml_tensor * bias_read_idxs = op->src[5];

    if (!src_tail || !top_k || !score || !blocks || !extra || !bias_read_idxs) {
        return false;
    }
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) ||
            src_tail->type != op->type ||
            src_tail->ne[2] != 1 || op->ne[2] != 1 || op->ne[3] != 1 ||
            op->ne[0] <= 0 ||
            src_tail->ne[1] * src_tail->ne[3] != op->ne[1] ||
            src_tail->nb[0] != ggml_type_size(op->type) ||
            op->nb[0] != ggml_type_size(op->type) ||
            op->nb[1] % ggml_type_size(op->type) != 0) {
        return false;
    }
    const int64_t n_tokens = op->ne[1];
    return n_tokens > 0 &&
        top_k->type == GGML_TYPE_I32          && top_k->ne[1] == n_tokens                 && top_k->ne[2] == 1 && top_k->ne[3] == 1 &&
        score->type == GGML_TYPE_F32          && score->ne[1] == n_tokens                 && score->ne[2] == 1 && score->ne[3] == 1 &&
        blocks->type == GGML_TYPE_I32         && blocks->ne[1] == score->ne[0]            && blocks->ne[2] == 1 && blocks->ne[3] == 1 &&
        extra->type == GGML_TYPE_I32          && extra->ne[1] == n_tokens                 && extra->ne[2] == 1 && extra->ne[3] == 1 &&
        bias_read_idxs->type == GGML_TYPE_I32 && bias_read_idxs->ne[0] == src_tail->ne[0] &&
        bias_read_idxs->ne[1] == n_tokens     && bias_read_idxs->ne[2] == 1               && bias_read_idxs->ne[3] == 1;
}

template <typename T>
static void ggml_cuda_internal_qsa_body_mask_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_tail       = dst->src[0];
    const ggml_tensor * top_k          = dst->src[1];
    const ggml_tensor * score          = dst->src[2];
    const ggml_tensor * blocks         = dst->src[3];
    const ggml_tensor * extra          = dst->src[4];
    const ggml_tensor * bias_read_idxs = dst->src[5];

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const size_t  ts       = sizeof(T);
    const size_t  si       = sizeof(int32_t);
    const size_t  sf       = sizeof(float);
    const bool vec = (n_kv * ts) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    qsa_body_mask_kernel<T><<<dim3((uint32_t) n_tokens, 1, 1), CUDA_QSA_TAIL_MASK_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const T *) src_tail->data,
        (const int32_t *) top_k->data,
        (const float *) score->data,
        (const int32_t *) blocks->data,
        (const int32_t *) extra->data,
        (const int32_t *) bias_read_idxs->data,
        (T *) dst->data,
        n_kv,
        src_tail->ne[0],
        src_tail->ne[1],
        top_k->ne[0],
        blocks->ne[1],
        blocks->ne[0],
        extra->ne[0],
        src_tail->nb[1] / ts, src_tail->nb[3] / ts,
        dst->nb[1] / ts,
        top_k->nb[0] / si, top_k->nb[1] / si,
        score->nb[0] / sf, score->nb[1] / sf,
        blocks->nb[0] / si, blocks->nb[1] / si,
        extra->nb[0] / si, extra->nb[1] / si,
        bias_read_idxs->nb[0] / si, bias_read_idxs->nb[1] / si,
        vec);
}

static void ggml_cuda_internal_qsa_body_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            ggml_cuda_internal_qsa_body_mask_launch<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_internal_qsa_body_mask_launch<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// ---------------------------------------------------------------------------
// ggml_inkling2_mix

struct cuda_mix_params {
    const float * state[8];
    const float * weight;
    const float * query;
    float       * dst;
    int n;
    int n_t;
    int n_q;
    int n_k;
    float eps;
    float eps_out;
};

template<int NK>
static __global__ void inkling2_mix_kernel(
        const float * s0, const float * s1, const float * s2, const float * s3,
        const float * s4, const float * s5, const float * s6, const float * s7,
        const float * weight, const float * query, float * dst,
        int n, int n_t, int n_q, float eps, float eps_out) {
    constexpr int n_k = NK;
    const int t = blockIdx.x;
    const int q = blockIdx.y;
    if (t >= n_t || q >= n_q) {
        return;
    }
    __shared__ const float * st[8];
    __shared__ float red[32];
    __shared__ float inv_s[8];
    __shared__ float dot_s[8];
    __shared__ float w_s[8];
    __shared__ float psq[8][32];
    __shared__ float pdot[8][32];

    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarp = nth >> 5;
    if (tid < 8) {
        const float * sp = s0;
        if (tid == 1) sp = s1;
        else if (tid == 2) sp = s2;
        else if (tid == 3) sp = s3;
        else if (tid == 4) sp = s4;
        else if (tid == 5) sp = s5;
        else if (tid == 6) sp = s6;
        else if (tid == 7) sp = s7;
        st[tid] = sp;
    }
    __syncthreads();

    const float * qp = query + (size_t) q*n;
    constexpr int wps = 32 / NK;
    const int state = wps > 0 ? warp / wps : n_k;
    if (state < n_k) {
        const int sw = warp - state*wps;
        const float * s = st[state] + (size_t) t*n;
        float sq = 0.0f;
        float dot = 0.0f;
        for (int i = lane + 32*sw; i < n; i += 32*wps) {
            const float sv = s[i];
            sq  += sv*sv;
            dot += sv*qp[i];
        }
        sq  = warp_reduce_sum_f(sq);
        dot = warp_reduce_sum_f(dot);
        if (lane == 0) {
            psq[state][sw] = sq;
            pdot[state][sw] = dot;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float inv_sqrt_n = rsqrtf((float) n);
        float peak = -INFINITY;
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < wps; ++w) {
                sq += psq[k][w];
                dot += pdot[k][w];
            }
            inv_s[k] = rsqrtf(sq / (float) n + eps);
            dot_s[k] = dot;
            w_s[k] = dot * inv_s[k] * inv_sqrt_n;
            peak = fmaxf(peak, w_s[k]);
        }
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            w_s[k] = __expf(w_s[k] - peak);
            total += w_s[k];
        }
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            w_s[k] = w_s[k] * inv_s[k] / total;
        }
    }
    __syncthreads();

    float * out = dst + ((size_t) q*n_t + t)*n;
    for (int i = tid; i < n; i += nth) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            s += st[k][(size_t) t*n + i] * w_s[k];
        }
        out[i] = s;
    }

    if (weight != nullptr) {
        __syncthreads();
        float sq = 0.0f;
        for (int i = tid; i < n; i += nth) {
            const float v = out[i];
            sq += v*v;
        }
        const float sq_sum = block_reduce_sum_f(sq, red);
        const float inv_out = rsqrtf(sq_sum / (float) n + eps_out);
        for (int i = tid; i < n; i += nth) {
            out[i] = out[i] * inv_out * weight[i];
        }
    }
}

static bool ggml_cuda_internal_mix_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * query = op->src[0];
    if (query->type != GGML_TYPE_F32 || !ggml_is_contiguous(query)) {
        return false;
    }
    float eps_out;
    memcpy(&eps_out, &op->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(eps_out));
    int total = 0;
    while (total < GGML_MAX_SRC - 1 && op->src[1 + total] != nullptr) {
        ++total;
    }
    if (total < 1) {
        return false;
    }
    const int n_k = eps_out > 0.0f ? total - 1 : total;
    if (n_k < 1 || n_k > 8) {
        return false;
    }
    for (int k = 0; k < n_k; ++k) {
        const ggml_tensor * s = op->src[1 + k];
        if (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != op->ne[0]) {
            return false;
        }
    }
    if (eps_out > 0.0f) {
        const ggml_tensor * w = op->src[total];
        if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != op->ne[0]) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cuda_mix_params p = {};
    memcpy(&p.eps,     &dst->op_params[GGML_INTERNAL_OP_PARAMS],     sizeof(float));
    memcpy(&p.eps_out, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));

    const ggml_tensor * query = dst->src[0];
    p.query = (const float *) query->data;
    int total = 0;
    while (total < GGML_MAX_SRC - 1 && dst->src[1 + total] != nullptr) {
        ++total;
    }
    p.n_k = total;
    if (p.eps_out > 0.0f) {
        p.weight = (const float *) dst->src[total]->data;
        --p.n_k;
    } else {
        p.weight = nullptr;
    }
    for (int k = 0; k < p.n_k; ++k) {
        p.state[k] = (const float *) dst->src[1 + k]->data;
    }
    p.dst   = (float *) dst->data;
    p.n     = (int) dst->ne[0];
    p.n_t   = (int) dst->ne[1];
    p.n_q   = (int) query->ne[1];

    const dim3 grid(p.n_t, p.n_q, 1);
    const float * s[8] = {};
    for (int k = 0; k < p.n_k && k < 8; ++k) {
        s[k] = p.state[k];
    }
#define LAUNCH_MIX(NK) inkling2_mix_kernel<NK><<<grid, 1024, 0, ctx.stream()>>>( \
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], \
        p.weight, p.query, p.dst, p.n, p.n_t, p.n_q, p.eps, p.eps_out)
    switch (p.n_k) {
        case 1: LAUNCH_MIX(1); break;
        case 2: LAUNCH_MIX(2); break;
        case 3: LAUNCH_MIX(3); break;
        case 4: LAUNCH_MIX(4); break;
        case 5: LAUNCH_MIX(5); break;
        case 6: LAUNCH_MIX(6); break;
        case 7: LAUNCH_MIX(7); break;
        default: LAUNCH_MIX(8); break;
    }
#undef LAUNCH_MIX
}

// ---------------------------------------------------------------------------
// ggml_inkling2_situ

static __global__ void inkling2_situ_kernel(
        const float * gate_up, const float * weight, float * dst,
        int n, int rows, float beta, float lb) {
    const int64_t idx = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    const int64_t total = (int64_t) rows*n;
    if (idx >= total) {
        return;
    }
    const int r = (int) (idx / n);
    const int i = (int) (idx % n);
    const float g = gate_up[(int64_t) r*2*n + i];
    const float u = gate_up[(int64_t) r*2*n + n + i];
    const float act = beta*tanhf(g/beta) / (1.0f + expf(-g));
    dst[idx] = act*lb*tanhf(u/lb)*weight[r];
}

static bool ggml_cuda_internal_situ_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * w = op->src[1];
    return a != nullptr && w != nullptr &&
        a->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(a) && ggml_is_contiguous(w) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float beta, lb;
    memcpy(&beta, &dst->op_params[GGML_INTERNAL_OP_PARAMS],     sizeof(float));
    memcpy(&lb,   &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int n    = (int) dst->ne[0];
    const int rows = (int) ggml_nrows(dst);
    const int64_t total = (int64_t) n*rows;
    const int64_t blocks = (total + 255) / 256;
    inkling2_situ_kernel<<<blocks, 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
        (float *) dst->data, n, rows, beta, lb);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_conv

static __global__ void inkling2_conv_kernel(
        const float * x, const float * past, const float * weight, const float * res,
        float * cell, float * dst, int n, int n_t, int n_past, float scale) {
    const int c = (int) blockIdx.x*blockDim.x + threadIdx.x;
    const int t = (int) blockIdx.y;
    if (c >= n || t >= n_t) {
        return;
    }
    const int n_conv = n_past + 1;
    float sum = x[(int64_t) t*n + c];
    for (int j = 0; j < n_conv; ++j) {
        const int s = t + j;
        const float v = s < n_past ? past[(int64_t) c*n_past + s]
                                   : x[(int64_t) (s - n_past)*n + c];
        sum += weight[(int64_t) c*n_conv + j] * v;
    }
    dst[(int64_t) t*n + c] = sum*scale + (res != nullptr ? res[(int64_t) t*n + c] : 0.0f);
    if (cell != nullptr && t == 0) {
        for (int s = 0; s < n_past; ++s) {
            const int idx = n_t + s;
            const float v = idx < n_past ? past[(int64_t) c*n_past + idx]
                                         : x[(int64_t) (idx - n_past)*n + c];
            cell[(int64_t) c*n_past + s] = v;
        }
    }
}

static bool ggml_cuda_internal_conv_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
            return false;
        }
    }
    for (int i = 3; i <= 4; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s != nullptr && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s))) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float scale, flags_f;
    memcpy(&scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(float));
    memcpy(&flags_f, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int n      = (int) dst->ne[0];
    const int n_t    = (int) dst->ne[1];
    const int n_past = (int) dst->src[2]->ne[0] - 1;
    const dim3 grid((n + 255) / 256, n_t, 1);
    const bool fused_state = flags_f > 0.5f && dst->src[4] != nullptr;
    inkling2_conv_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
        (const float *) dst->src[2]->data,
        dst->src[3] != nullptr ? (const float *) dst->src[3]->data : nullptr,
        fused_state ? (float *) dst->src[4]->data : nullptr,
        (float *) dst->data, n, n_t, n_past, scale);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_gate

static __global__ void inkling2_gate_kernel(
        const float * x, const float * m, const float * g, const float * f,
        float * dst, int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = (1.0f - tanhf(f[i]))*x[i] + tanhf(g[i])*m[i];
}

static bool ggml_cuda_internal_gate_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
            !ggml_are_same_shape(s, op)) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    const int64_t blocks = (n + 255) / 256;
    inkling2_gate_kernel<<<blocks, 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
        (const float *) dst->src[2]->data, (const float *) dst->src[3]->data,
        (float *) dst->data, n);
}

// ---------------------------------------------------------------------------
// rotation helper: y = (Q x H)(sign*x), shared by rot and mul_mat_id_tb

static __device__ __forceinline__ void inkling2_rotate_shared(
        float * sh, float * out, const float * x, const float * sign, const float * q,
        int n, int n_q, int n_h) {
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    for (int i = tid; i < n; i += nth) {
        sh[i] = sign[i] * x[i];
    }
    __syncthreads();

    for (int len = 1; len < n_h; len <<= 1) {
        const int mask = len - 1;
        for (int p = tid; p < n/2; p += nth) {
            const int base = (p & ~mask) << 1;
            const int j    = p & mask;
            const float a = sh[base + j];
            const float b = sh[base + j + len];
            sh[base + j]       = a + b;
            sh[base + j + len] = a - b;
        }
        __syncthreads();
    }

    const float norm = 1.0f / sqrtf((float) n_h);
    const int lnh = 31 - __clz(n_h);
    for (int idx = tid; idx < n; idx += nth) {
        const int j = idx & (n_h - 1);
        const int i = idx >> lnh;
        float s = 0.0f;
        for (int k = 0; k < n_q; ++k) {
            s += __ldg(q + i*n_q + k) * sh[k*n_h + j];
        }
        out[idx] = s * norm;
    }
    __syncthreads();
}

template<int NQ>
static __device__ __forceinline__ void inkling2_rotate_shared_nq(
        float * sh, float * out, const float * x, const float * sign, const float * q,
        int n, int n_h) {
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    for (int i = tid; i < n; i += nth) {
        sh[i] = sign[i] * x[i];
    }
    __syncthreads();

    for (int len = 1; len < n_h; len <<= 1) {
        const int mask = len - 1;
        for (int p = tid; p < n/2; p += nth) {
            const int base = (p & ~mask) << 1;
            const int j    = p & mask;
            const float a = sh[base + j];
            const float b = sh[base + j + len];
            sh[base + j]       = a + b;
            sh[base + j + len] = a - b;
        }
        __syncthreads();
    }

    const float norm = 1.0f / sqrtf((float) n_h);
    const int lnh = 31 - __clz(n_h);
    for (int idx = tid; idx < n; idx += nth) {
        const int j = idx & (n_h - 1);
        const int i = idx >> lnh;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NQ; ++k) {
            s += __ldg(q + i*NQ + k) * sh[k*n_h + j];
        }
        out[idx] = s * norm;
    }
    __syncthreads();
}

// ggml_inkling2_rot: rotate x and quantize each 128 values to int8
template<int NQ>
static __global__ __launch_bounds__(512, 1) void inkling2_rot_kernel(
        const float * x, const float * sign, const float * q,
        char * dst, int64_t dst_nb1,
        int n, int n_q, int n_h) {
    const int t = (int) blockIdx.x;
    __shared__ float sh[4096];
    __shared__ float rot[4096];
    __shared__ uint32_t peaks[32];
    if constexpr (NQ > 0) {
        inkling2_rotate_shared_nq<NQ>(sh, rot, x + (size_t) t*n, sign, q, n, n_h);
    } else {
        inkling2_rotate_shared(sh, rot, x + (size_t) t*n, sign, q, n, n_q, n_h);
    }

    float * scales = (float *) (dst + (size_t) t*dst_nb1);
    int8_t * values = (int8_t *) (scales + n/128);
    const int n_tiles = n / 128;
    const int tid = (int) threadIdx.x;
    if (tid < 32) {
        peaks[tid] = 0;
    }
    __syncthreads();
    const int lane = tid & 31;
    for (int base = 0; base < n; base += (int) blockDim.x) {
        const int i = base + tid;
        const float v = i < n ? fabsf(rot[i]) : 0.0f;
        const float vm = warp_reduce_max_f(v);
        if (lane == 0 && i < n) {
            atomicMax(&peaks[i / 128], __float_as_uint(vm));
        }
    }
    __syncthreads();
    if (tid < n_tiles) {
        scales[tid] = __uint_as_float(peaks[tid]) / 127.0f;
    }
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float peak = __uint_as_float(peaks[i / 128]);
        const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
        const int v = __float2int_rn(rot[i] * inv);
        values[i] = (int8_t) (v > 127 ? 127 : (v < -127 ? -127 : v));
    }
}

static bool ggml_cuda_internal_rot_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_I32 || op->src[0] == nullptr || op->src[1] == nullptr || op->src[2] == nullptr) {
        return false;
    }
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * sign = op->src[1];
    const ggml_tensor * q = op->src[2];
    if (x->type != GGML_TYPE_F32 || sign->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(sign) || !ggml_is_contiguous(q)) {
        return false;
    }
    const int64_t n = x->ne[0];
    const int64_t n_q = q->ne[0];
    if (n <= 0 || n > 4096 || n % 128 != 0 || n_q < 1 || n_q > 9 || q->ne[1] != n_q || n % n_q != 0) {
        return false;
    }
    const int64_t n_h = n / n_q;
    if ((n_h & (n_h - 1)) != 0) {
        return false;
    }
    return true;
}

static void ggml_cuda_internal_rot(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * sign = dst->src[1];
    const ggml_tensor * q = dst->src[2];
    const int n = (int) x->ne[0];
    const int n_t = (int) x->ne[1];
    const int n_q = (int) q->ne[0];
    const int n_h = n / n_q;
    if (n_q == 9) {
        inkling2_rot_kernel<9><<<n_t, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) sign->data, (const float *) q->data,
            (char *) dst->data, dst->nb[1], n, n_q, n_h);
    } else if (n_q == 3) {
        inkling2_rot_kernel<3><<<n_t, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) sign->data, (const float *) q->data,
            (char *) dst->data, dst->nb[1], n, n_q, n_h);
    } else {
        inkling2_rot_kernel<0><<<n_t, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) sign->data, (const float *) q->data,
            (char *) dst->data, dst->nb[1], n, n_q, n_h);
    }
}

// ---------------------------------------------------------------------------
// ggml_inkling2_nf

// Warp lanes are 32 consecutive rows, so every word load is one coalesced
// 128-byte line. Eight warps split the groups of one 32-row block; each warp
// decodes 64 codes at a time into packed int8 and uses dp4a on the rotated y.
template<int BITS, int GROUP, bool SPLIT>
static __global__ __launch_bounds__(256, 6) void inkling2_nf_kernel_t(
        const uint32_t * data, const uint32_t * table, const char * y,
        float * dst, int64_t y_nb1,
        int n_words, int n_groups, int n_rows, int n_tokens,
        int n_cols, int n_splits, float * partial_out) {
    constexpr int TABLE_OFF  = BITS == 3 ? 0 : BITS == 4 ? 64 : 320;
    constexpr int TABLE_SIZE = 1 << (2*BITS);
    constexpr int MASK       = TABLE_SIZE - 1;
    constexpr int NW         = 2*BITS; // words for 64 codes of one lane
    constexpr int CHUNKS     = GROUP / 64;

    const int warp  = (int) (threadIdx.x >> 5);
    const int lane  = (int) (threadIdx.x & 31);
    const int rblk  = (int) blockIdx.x;
    const int r     = rblk*32 + lane;
    const int t     = (int) blockIdx.y;
    const int split = SPLIT ? (int) blockIdx.z : 0;
    if (t >= n_tokens) {
        return;
    }

    constexpr int NWARPS = 8;
    __shared__ uint32_t table_sh[TABLE_SIZE];
    __shared__ float    partial[NWARPS][32];
    for (int i = (int) threadIdx.x; i < TABLE_SIZE; i += (int) blockDim.x) {
        table_sh[i] = __ldg(table + TABLE_OFF + i);
    }
    __syncthreads();

    const char * yrow = y + (size_t) t*y_nb1;
    const float * yscales = (const float *) yrow;
    const uint32_t * ywords = (const uint32_t *) (yrow + (size_t) (n_cols/128)*sizeof(float));
    const float norm = __uint_as_float(__ldg(table + 1344 + BITS - 3));

    const int g_beg = SPLIT ? (split*n_groups)/n_splits : 0;
    const int g_end = SPLIT ? ((split + 1)*n_groups)/n_splits : n_groups;
    float total = 0.0f;
    for (int g = g_beg + warp; g < g_end; g += NWARPS) {
        const uint32_t * words = data + ((size_t) rblk*n_groups + g)*n_words;
        const float scale = __half2float(((const __half *) words)[lane]);

        int isum = 0;
        #pragma unroll
        for (int u = 0; u < CHUNKS; ++u) {
            uint32_t w[NW + 1];
            #pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = __ldg(words + 16 + (u*NW + j)*32 + lane);
            }
            w[NW] = 0;
            const uint32_t * yw = ywords + (g*GROUP + u*64)/4;
            #pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const uint2 yv = *reinterpret_cast<const uint2 *>(yw + i);
                #pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    const int ic = i + ii;
                    uint32_t pair[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int pos = (2*ic + j)*2*BITS;
                        const int s   = pos & 31;
                        const int wi  = pos >> 5;
                        uint32_t code;
                        if (s + 2*BITS > 32) {
                            code = (w[wi + 1] << (32 - s)) | (w[wi] >> s);
                        } else {
                            code = w[wi] >> s;
                        }
                        pair[j] = table_sh[code & MASK];
                    }
                    const int c = (int) __byte_perm(pair[0], pair[1], 0x5410u);
                    isum = __dp4a(c, ii == 0 ? (int) yv.x : (int) yv.y, isum);
                }
            }
        }
        total += (float) isum * scale * __ldg(yscales + g*GROUP/128);
    }

    partial[warp][lane] = total;
    __syncthreads();
    if (warp == 0 && r < n_rows) {
        float sum = partial[0][lane];
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            sum += partial[w][lane];
        }
        if constexpr (SPLIT) {
            partial_out[((size_t) split*n_tokens + t)*n_rows + r] = sum*norm;
        } else {
            dst[(size_t) t*n_rows + r] = sum*norm;
        }
    }
}

static __global__ void inkling2_nf_reduce_kernel(
        const float * partial, const uint32_t * table, int bits,
        float * dst, int n_rows, int n_tokens, int n_splits) {
    const int idx = (int) blockIdx.x*blockDim.x + (int) threadIdx.x;
    const int total = n_rows*n_tokens;
    if (idx >= total) {
        return;
    }
    const int t = idx / n_rows;
    const int r = idx - t*n_rows;
    float sum = 0.0f;
    for (int k = 0; k < n_splits; ++k) {
        sum += partial[((size_t) k*n_tokens + t)*n_rows + r];
    }
    (void) table; (void) bits;
    dst[(size_t) t*n_rows + r] = sum;
}

static bool ggml_cuda_internal_nf_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || op->src[0] == nullptr || op->src[1] == nullptr || op->src[2] == nullptr) {
        return false;
    }
    const ggml_tensor * data = op->src[0];
    const ggml_tensor * table = op->src[1];
    const ggml_tensor * y = op->src[2];
    if (data->type != GGML_TYPE_I32 || table->type != GGML_TYPE_I32 || y->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(data) || !ggml_is_contiguous(table) || !ggml_is_contiguous(y)) {
        return false;
    }
    const int64_t n_words = data->ne[0];
    const int64_t n_groups = data->ne[1];
    // The loader's dummy rotation tensor always has the 2304-column layout,
    // so validate the packed word count instead of deriving columns from y.
    if (n_groups <= 0 || y->ne[0] <= 0) {
        return false;
    }
    // Derive group/bits from the packed word count: the loader's dummy rotation
    // tensor can have a different column count than this node's real input.
    int64_t group = 0, bits = 0;
    switch (n_words) {
        case 16 + 128*3: group = 128; bits = 3; break;
        case 16 + 128*4: group = 128; bits = 4; break;
        case 16 + 128*5: group = 128; bits = 5; break;
        case 16 +  64*3: group =  64; bits = 3; break;
        case 16 +  64*4: group =  64; bits = 4; break;
        case 16 +  64*5: group =  64; bits = 5; break;
        default: return false;
    }
    const int64_t n_cols = group*n_groups;
    if (n_cols > 0 && y->ne[0] <= 0) {
        return false;
    }
    if (n_cols % 256 != 0 || y->nb[1] % 8 != 0) {
        return false;
    }
    if (op->ne[0] > data->ne[2]*32) {
        return false;
    }
    return true;
}

static void ggml_cuda_internal_nf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * data = dst->src[0];
    const ggml_tensor * table = dst->src[1];
    const ggml_tensor * y = dst->src[2];
    const int n_words  = (int) data->ne[0];
    const int n_groups = (int) data->ne[1];
    const int n_rows   = (int) dst->ne[0];
    const int n_tokens = (int) dst->ne[1];
    if (n_rows <= 0 || n_tokens <= 0) {
        return;
    }
    const int group    = (n_words - 16) == 128*3 || (n_words - 16) == 128*4 || (n_words - 16) == 128*5 ? 128 : 64;
    const int bits     = (n_words - 16) / group;
    const int n_cols   = group*n_groups;
    const int rowblocks = (n_rows + 31)/32;
    const int base_blocks = rowblocks*n_tokens;
    int n_splits = 1;
    if (base_blocks < 30 && n_groups > 1) {
        n_splits = (30 + base_blocks - 1)/base_blocks;
        if (n_splits > n_groups) n_splits = n_groups;
    }
    const dim3 grid(rowblocks, n_tokens, n_splits);
    ggml_cuda_pool_alloc<float> partial_alloc(ctx.pool(), (size_t) (n_splits > 1 ? n_splits*n_tokens*n_rows : 1));
    float * partial_ptr = n_splits > 1 ? partial_alloc.get() : nullptr;
#define LAUNCH_NF(B, G, SP) inkling2_nf_kernel_t<B, G, SP><<<grid, 256, 0, ctx.stream()>>>(         (const uint32_t *) data->data, (const uint32_t *) table->data,         (const char *) y->data, (float *) dst->data, y->nb[1],         n_words, n_groups, n_rows, n_tokens, n_cols, n_splits, partial_ptr)
#define LAUNCH_NF_SPLIT(B, G) do { if (n_splits > 1) LAUNCH_NF(B, G, true); else LAUNCH_NF(B, G, false); } while (0)
    if (group == 128) {
        if (bits == 3) { LAUNCH_NF_SPLIT(3, 128); }
        else if (bits == 4) { LAUNCH_NF_SPLIT(4, 128); }
        else { LAUNCH_NF_SPLIT(5, 128); }
    } else {
        if (bits == 3) { LAUNCH_NF_SPLIT(3, 64); }
        else if (bits == 4) { LAUNCH_NF_SPLIT(4, 64); }
        else { LAUNCH_NF_SPLIT(5, 64); }
    }
#undef LAUNCH_NF_SPLIT
#undef LAUNCH_NF
    if (n_splits > 1) {
        const int total = n_rows*n_tokens;
        inkling2_nf_reduce_kernel<<<(total + 255)/256, 256, 0, ctx.stream()>>>(
            partial_ptr, (const uint32_t *) table->data, bits, (float *) dst->data,
            n_rows, n_tokens, n_splits);
    }
}

static bool ggml_cuda_internal_nf_split_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->ne[2] != 3) {
        return false;
    }
    const ggml_tensor * data = op->src[0];
    const ggml_tensor * table = op->src[1];
    const ggml_tensor * y = op->src[2];
    if (!data || !table || !y || data->type != GGML_TYPE_I32 || table->type != GGML_TYPE_I32 ||
        y->type != GGML_TYPE_I32 || !ggml_is_contiguous(data) || !ggml_is_contiguous(table) || !ggml_is_contiguous(y)) {
        return false;
    }
    const int64_t n_words = data->ne[0];
    const int64_t n_groups = data->ne[1];
    const int64_t group = (n_words - 16) == 128*3 || (n_words - 16) == 128*4 || (n_words - 16) == 128*5 ? 128 : 64;
    const int64_t bits = (n_words - 16) / group;
    if (bits < 3 || bits > 5 || n_groups <= 1 || y->ne[1] != 1) {
        return false;
    }
    const int64_t n_cols = group*n_groups;
    return (n_cols % 256 == 0) && (y->nb[1] % 8 == 0) && (op->ne[0]*op->ne[1] <= data->ne[2]*32);
}

static void ggml_cuda_internal_nf_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * data = dst->src[0];
    const ggml_tensor * table = dst->src[1];
    const ggml_tensor * y = dst->src[2];
    const int n_words  = (int) data->ne[0];
    const int n_groups = (int) data->ne[1];
    const int n_rows   = (int) (dst->ne[0]*dst->ne[1]);
    const int group    = (n_words - 16) == 128*3 || (n_words - 16) == 128*4 || (n_words - 16) == 128*5 ? 128 : 64;
    const int bits     = (n_words - 16) / group;
    const int n_cols   = group*n_groups;
    const int rowblocks = (n_rows + 31)/32;
    const dim3 grid(rowblocks, 1, 3);
#define LAUNCH_NFS(B, G) inkling2_nf_kernel_t<B, G, true><<<grid, 256, 0, ctx.stream()>>>(         (const uint32_t *) data->data, (const uint32_t *) table->data,         (const char *) y->data, (float *) dst->data, y->nb[1],         n_words, n_groups, n_rows, 1, n_cols, 3, (float *) dst->data)
    if (group == 128) {
        if (bits == 3) { LAUNCH_NFS(3, 128); }
        else if (bits == 4) { LAUNCH_NFS(4, 128); }
        else { LAUNCH_NFS(5, 128); }
    } else {
        if (bits == 3) { LAUNCH_NFS(3, 64); }
        else if (bits == 4) { LAUNCH_NFS(4, 64); }
        else { LAUNCH_NFS(5, 64); }
    }
#undef LAUNCH_NFS
}

// ---------------------------------------------------------------------------
// ggml_inkling2_unsort

static __global__ void inkling2_unsort_kernel(
        const int32_t * pos, const float * p1, const float * p2,
        const float * p3, const float * p4,
        int l1, int l2, int l3, int l4,
        float * dst, int n) {
    const int t = blockIdx.y;
    const int i = (int) blockIdx.x*blockDim.x + (int) threadIdx.x;
    if (i >= n) {
        return;
    }
    int j = __ldg(pos + i);
    float v;
    if (j < l1) {
        v = p1[(size_t) t*l1 + j];
    } else if ((j -= l1) < l2) {
        v = p2[(size_t) t*l2 + j];
    } else if ((j -= l2) < l3) {
        v = p3[(size_t) t*l3 + j];
    } else {
        j -= l3;
        v = p4[(size_t) t*l4 + j];
    }
    dst[(size_t) t*n + i] = v;
}

static bool ggml_cuda_internal_unsort_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * pos = op->src[0];
    if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos)) {
        return false;
    }
    for (int i = 1; i <= 4; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_unsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * s1 = dst->src[1];
    const ggml_tensor * s2 = dst->src[2];
    const ggml_tensor * s3 = dst->src[3];
    const ggml_tensor * s4 = dst->src[4];
    const int n = (int) dst->ne[0];
    const dim3 grid((n + 255)/256, (int) dst->ne[1], 1);
    inkling2_unsort_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const int32_t *) dst->src[0]->data,
        (const float *) s1->data, (const float *) s2->data,
        (const float *) s3->data, (const float *) s4->data,
        (int) s1->ne[0], (int) s2->ne[0], (int) s3->ne[0], (int) s4->ne[0],
        (float *) dst->data, n);
}

static __global__ void inkling2_sigmul_kernel(const float * x, const float * gate, float * dst, int n) {
    const int i = (int) blockIdx.x*blockDim.x + (int) threadIdx.x;
    if (i < n) {
        dst[i] = x[i] / (1.0f + expf(-gate[i]));
    }
}

static bool ggml_cuda_internal_sigmul_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * s = op->src[i];
        if (!s || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || ggml_nelements(s) != ggml_nelements(op)) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_sigmul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = (int) ggml_nelements(dst);
    inkling2_sigmul_kernel<<<(n + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (float *) dst->data, n);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_bias

static __global__ void inkling2_bias_kernel(
        const float * table, const float * rvec, const float * sink,
        const float * scale, const float * tau, float * dst,
        int n, int n_rel, int n_head, int has_tau, float threshold) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarp = (int) (blockDim.x >> 5);
    const int i = (int) blockIdx.y*nwarp + warp;
    __shared__ float rrc[1024];
    __shared__ float red[32];
    const float * rr = rvec + (size_t) r*n_rel;
    if (scale != nullptr) {
        const float * sr = scale + (size_t) (r % n_head)*n_rel;
        float sq = 0.0f;
        for (int j = tid; j < n_rel; j += (int) blockDim.x) {
            const float y = __ldg(rr + j) * __ldg(sr + j);
            rrc[j] = y;
            sq += y*y;
        }
        sq = block_reduce_sum_f(sq, red);
        float f = threshold / fmaxf(sqrtf(sq), threshold);
        if (has_tau) {
            f *= __ldg(tau + r / n_head);
        }
        for (int j = tid; j < n_rel; j += (int) blockDim.x) {
            rrc[j] *= f;
        }
        __syncthreads();
        rr = rrc;
    }
    const float s = __ldg(sink + r);
    if (i < n - 1) {
        const float * tr = table + (size_t) i*n_rel;
        float sum = 0.0f;
        for (int j = lane; j < n_rel; j += 32) {
            sum += __ldg(tr + j) * (scale != nullptr ? rr[j] : __ldg(rr + j));
        }
        sum = warp_reduce_sum_f(sum);
        if (lane == 0) {
            dst[(size_t) r*n + i] = sum - s;
        }
    }
    if (tid == 0 && blockIdx.y == 0) {
        dst[(size_t) r*n + n - 1] = -s;
    }
}

static __global__ void inkling2_bias_warp_kernel(
        const float * table, const float * rvec, const float * sink,
        const float * scale, const float * tau, float * dst,
        int n, int n_head, int has_tau, float threshold, int n_split) {
    constexpr int NR = 16;
    constexpr int ROWS = 24;
    __shared__ float rr[ROWS][NR + 1];
    const int tid = (int) threadIdx.x;
    for (int idx = tid; idx < ROWS*NR; idx += (int) blockDim.x) {
        const int r = idx / NR;
        const int j = idx - r*NR;
        float v = 0.0f;
        for (int sp = 0; sp < n_split; ++sp) {
            v += __ldg(rvec + (size_t) sp*ROWS*NR + idx);
        }
        rr[r][j] = v;
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (scale != nullptr) {
        for (int r = warp; r < ROWS; r += 16) {
            const float * sr = scale + (size_t) (r % n_head)*NR;
            float sq = 0.0f;
            for (int j = lane; j < NR; j += 32) {
                const float y = rr[r][j] * __ldg(sr + j);
                rr[r][j] = y;
                sq += y*y;
            }
            sq = warp_reduce_sum_f(sq);
            float f = threshold / fmaxf(sqrtf(sq), threshold);
            if (has_tau) {
                f *= __ldg(tau);
            }
            for (int j = lane; j < NR; j += 32) {
                rr[r][j] *= f;
            }
        }
        __syncthreads();
    }
    const int i = (int) blockIdx.x*16 + warp;
    if (lane < ROWS) {
        if (i < n - 1) {
            const float * tr = table + (size_t) i*NR;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < NR; ++j) {
                acc += __ldg(tr + j) * rr[lane][j];
            }
            dst[(size_t) lane*n + i] = acc - __ldg(sink + lane);
        }
        if (blockIdx.x == 0 && warp == 0) {
            dst[(size_t) lane*n + (n - 1)] = -__ldg(sink + lane);
        }
    }
}

static bool ggml_cuda_internal_bias_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        const ggml_tensor * s = op->src[i];
        if (i < 3 && s == nullptr) {
            return false;
        }
        if (s != nullptr && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s))) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * rvec  = dst->src[1];
    const ggml_tensor * scale = dst->src[3];
    const ggml_tensor * tau   = dst->src[4];
    const int n = (int) dst->ne[0];
    const int n_rel = (int) table->ne[0];
    const int n_head = (int) rvec->ne[1];
    const int rows = (int) ggml_nrows(dst);
    float threshold = 0.0f, flags_f = 0.0f;
    memcpy(&threshold, &dst->op_params[GGML_INTERNAL_OP_PARAMS],     sizeof(float));
    memcpy(&flags_f,   &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int has_tau = (int) flags_f != 0 && tau != nullptr;
    if (rows == 24 && n_rel == 16) {
        const int n_split = (rvec->ne[2] > 1) ? (int) rvec->ne[2] : 1;
        const dim3 grid((n - 1 + 15)/16, 1, 1);
        inkling2_bias_warp_kernel<<<grid, 512, 0, ctx.stream()>>>(
            (const float *) table->data, (const float *) rvec->data,
            (const float *) dst->src[2]->data,
            scale ? (const float *) scale->data : nullptr,
            tau ? (const float *) tau->data : nullptr,
            (float *) dst->data, n, n_head, has_tau, threshold, n_split);
        return;
    }
    const dim3 grid(rows, (n - 1 + 3)/4, 1);
    inkling2_bias_kernel<<<grid, 128, 0, ctx.stream()>>>(
        (const float *) table->data, (const float *) rvec->data,
        (const float *) dst->src[2]->data,
        scale ? (const float *) scale->data : nullptr,
        tau ? (const float *) tau->data : nullptr,
        (float *) dst->data, n, n_rel, n_head, has_tau, threshold);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_clip

static __global__ void inkling2_clip_kernel(
        const float * x, const float * scale, const float * tau,
        float * dst, int n, int n_head, int has_scale, int has_tau, float threshold) {
    const int r = (int) blockIdx.x;
    const float * xr = x + (size_t) r*n;
    float * d = dst + (size_t) r*n;
    __shared__ float ys[1024];
    __shared__ float red[32];
    float sq = 0.0f;
    const int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        float y = xr[i];
        if (has_scale) {
            y *= scale[(size_t) (r % n_head)*n + i];
        }
        ys[i] = y;
        sq += y*y;
    }
    const float sq_sum = block_reduce_sum_f(sq, red);
    float f = threshold / fmaxf(sqrtf(sq_sum), threshold);
    if (has_tau) {
        f *= tau[r / n_head];
    }
    for (int i = tid; i < n; i += blockDim.x) {
        d[i] = ys[i] * f;
    }
}

static bool ggml_cuda_internal_clip_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->src[0] == nullptr) {
        return false;
    }
    if (op->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[0])) {
        return false;
    }
    float flags_f;
    memcpy(&flags_f, &op->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int flags = (int) flags_f;
    const int n_src = 1 + (flags & 1 ? 1 : 0) + (flags & 2 ? 1 : 0);
    for (int i = 1; i < n_src; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
            return false;
        }
    }
    return op->ne[0] > 0 && op->ne[0] <= 1024;
}

static void ggml_cuda_internal_clip(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float threshold, flags_f;
    memcpy(&threshold, &dst->op_params[GGML_INTERNAL_OP_PARAMS],     sizeof(float));
    memcpy(&flags_f,   &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int flags = (int) flags_f;
    const ggml_tensor * scale = (flags & 1) ? dst->src[1] : nullptr;
    const ggml_tensor * tau   = (flags & 2) ? dst->src[flags & 1 ? 2 : 1] : nullptr;
    const int n = (int) dst->ne[0];
    const int n_head = (int) dst->ne[1];
    const int rows = (int) ggml_nrows(dst);
    inkling2_clip_kernel<<<rows, 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data,
        scale ? (const float *) scale->data : nullptr,
        tau ? (const float *) tau->data : nullptr,
        (float *) dst->data, n, n_head, scale != nullptr, tau != nullptr, threshold);
}

static __global__ void inkling2_clip_qk_kernel(
        const float * q, const float * k, const float * scale, const float * tau,
        float * dst, int n, int n_head, int n_head_kv, int has_tau, float threshold) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float ys[1024];
    __shared__ float red[32];
    const int is_k = r >= n_head;
    const int row = is_k ? r - n_head : r;
    const float * xr = (is_k ? k : q) + (size_t) row*n;
    float * d = dst + (size_t) r*n;
    float sq = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) {
        float y = __ldg(xr + i);
        if (!is_k) {
            y *= __ldg(scale + (size_t) (row % n_head)*n + i);
        }
        ys[i] = y;
        sq += y*y;
    }
    const float sq_sum = block_reduce_sum_f(sq, red);
    float f = threshold / fmaxf(sqrtf(sq_sum), threshold);
    if (!is_k && has_tau) {
        f *= __ldg(tau);
    }
    for (int i = tid; i < n; i += (int) blockDim.x) {
        d[i] = ys[i] * f;
    }
}

static bool ggml_cuda_internal_clip_qk_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        const ggml_tensor * s = op->src[i];
        if (i < 3 && s == nullptr) {
            return false;
        }
        if (s != nullptr && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s))) {
            return false;
        }
    }
    return op->ne[0] > 0 && op->ne[0] <= 1024;
}

static void ggml_cuda_internal_clip_qk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float threshold, flags_f;
    memcpy(&threshold, &dst->op_params[GGML_INTERNAL_OP_PARAMS],     sizeof(float));
    memcpy(&flags_f,   &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * scale = dst->src[2];
    const ggml_tensor * tau = dst->src[3];
    const int n = (int) dst->ne[0];
    const int n_head = (int) q->ne[1];
    const int n_head_kv = (int) k->ne[1];
    inkling2_clip_qk_kernel<<<n_head + n_head_kv, 256, 0, ctx.stream()>>>(
        (const float *) q->data, (const float *) k->data,
        (const float *) scale->data, tau ? (const float *) tau->data : nullptr,
        (float *) dst->data, n, n_head, n_head_kv, (int) flags_f != 0 && tau != nullptr, threshold);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_ctrl_down

static __device__ __forceinline__ float q8_0_get(const block_q8_0 * row, int idx) {
    const block_q8_0 * b = row + (idx >> 5);
    const float d = b->d;
    return d * (float) b->qs[idx & 31];
}

static __global__ void inkling2_ctrl_down_kernel(
        const float * x, const float * m, const char * w, int64_t w_nb1,
        float * dst, int n, int rank, float eps) {
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    if (r >= rank) {
        return;
    }
    __shared__ float red[32];
    const block_q8_0 * row = (const block_q8_0 *) (w + (size_t) r*w_nb1);
    const float * xr = x + (size_t) t*n;
    const float * mr = m + (size_t) t*n;
    float sum0 = 0.0f, sq0 = 0.0f, sum1 = 0.0f, sq1 = 0.0f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float xv = xr[i];
        const float mv = mr[i];
        sum0 += xv * q8_0_get(row, i);
        sq0  += xv * xv;
        sum1 += mv * q8_0_get(row, n + i);
        sq1  += mv * mv;
    }
    __shared__ float red4[4][32];
    sum0 = warp_reduce_sum_f(sum0);
    sq0  = warp_reduce_sum_f(sq0);
    sum1 = warp_reduce_sum_f(sum1);
    sq1  = warp_reduce_sum_f(sq1);
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (lane == 0) {
        red4[0][warp] = sum0;
        red4[1][warp] = sq0;
        red4[2][warp] = sum1;
        red4[3][warp] = sq1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (int) (blockDim.x >> 5);
        float s0 = 0.0f, q0 = 0.0f, s1 = 0.0f, q1 = 0.0f;
        for (int w = 0; w < nw; ++w) {
            s0 += red4[0][w];
            q0 += red4[1][w];
            s1 += red4[2][w];
            q1 += red4[3][w];
        }
        const float inv0 = rsqrtf(q0 / (float) n + eps);
        const float inv1 = rsqrtf(q1 / (float) n + eps);
        dst[(size_t) t*rank + r] = s0*inv0 + s1*inv1;
    }
}

static bool ggml_cuda_internal_ctrl_down_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || op->src[0] == nullptr || op->src[1] == nullptr || op->src[2] == nullptr) {
        return false;
    }
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * m = op->src[1];
    const ggml_tensor * w = op->src[2];
    if (x->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 || w->type != GGML_TYPE_Q8_0 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(m) || !ggml_is_contiguous(w)) {
        return false;
    }
    const int64_t n = x->ne[0];
    return n > 0 && (2*n) % 32 == 0;
}

static void ggml_cuda_internal_ctrl_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float eps;
    memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(float));
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * m = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const int n = (int) x->ne[0];
    const int rank = (int) dst->ne[0];
    const int n_t = (int) dst->ne[1];
    const dim3 grid(rank, n_t, 1);
    inkling2_ctrl_down_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) m->data,
        (const char *) w->data, w->nb[1], (float *) dst->data, n, rank, eps);
}

// ---------------------------------------------------------------------------
// ggml_inkling2_ctrl_gate

// One warp per output row; the 32 lanes cover the Q8_0 columns together.
static __global__ void inkling2_ctrl_gate_rows64_kernel(
        const float * x, const float * m, const float * a,
        const char * gain, int64_t gain_nb1,
        const char * forget, int64_t forget_nb1,
        float * dst, int n) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int i = (int) blockIdx.x*8 + warp;
    const int t = (int) blockIdx.y;
    if (i >= n) {
        return;
    }
    const float * at = a + (size_t) t*64;
    const block_q8_0 * gq = (const block_q8_0 *) (gain + (size_t) i*gain_nb1);
    const block_q8_0 * fq = (const block_q8_0 *) (forget + (size_t) i*forget_nb1);
    const float av0 = at[lane];
    const float av1 = at[lane + 32];
    const float gd0 = gq[0].d, gd1 = gq[1].d;
    const float fd0 = fq[0].d, fd1 = fq[1].d;
    float g = (float) gq[0].qs[lane] * gd0 * av0 + (float) gq[1].qs[lane] * gd1 * av1;
    float f = (float) fq[0].qs[lane] * fd0 * av0 + (float) fq[1].qs[lane] * fd1 * av1;
    g = warp_reduce_sum_f(g);
    f = warp_reduce_sum_f(f);
    if (lane == 0) {
        const float y = (1.0f - tanhf(f))*x[(size_t) t*n + i] + tanhf(g)*m[(size_t) t*n + i];
        dst[(size_t) t*n + i] = y;
    }
}

static __global__ void inkling2_ctrl_gate_rows_kernel(
        const float * x, const float * m, const float * a,
        const char * gain, int64_t gain_nb1,
        const char * forget, int64_t forget_nb1,
        float * dst, int n, int rank) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int i = (int) blockIdx.x*8 + warp;
    const int t = (int) blockIdx.y;
    if (i >= n) {
        return;
    }
    const float * at = a + (size_t) t*rank;
    const block_q8_0 * gq = (const block_q8_0 *) (gain + (size_t) i*gain_nb1);
    const block_q8_0 * fq = (const block_q8_0 *) (forget + (size_t) i*forget_nb1);
    float g = 0.0f;
    float f = 0.0f;
    for (int j = lane; j < rank; j += 32) {
        const float av = at[j];
        g += q8_0_get(gq, j) * av;
        f += q8_0_get(fq, j) * av;
    }
    g = warp_reduce_sum_f(g);
    f = warp_reduce_sum_f(f);
    if (lane == 0) {
        const float y = (1.0f - tanhf(f))*x[(size_t) t*n + i] + tanhf(g)*m[(size_t) t*n + i];
        dst[(size_t) t*n + i] = y;
    }
}

static __global__ void inkling2_rms_weight_inplace_kernel(
        float * dst, const float * weight, int n, int n_t, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= n_t) {
        return;
    }
    __shared__ float red[32];
    float * row = dst + (size_t) t*n;
    float sq = 0.0f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float v = row[i];
        sq += v*v;
    }
    const float sq_sum = block_reduce_sum_f(sq, red);
    const float inv = 1.0f / sqrtf(sq_sum / (float) n + eps);
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        row[i] = row[i] * inv * weight[i];
    }
}

static bool ggml_cuda_internal_ctrl_gate_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i <= 2; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
            return false;
        }
    }
    for (int i = 3; i <= 4; ++i) {
        const ggml_tensor * s = op->src[i];
        if (s == nullptr || s->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(s)) {
            return false;
        }
    }
    const ggml_tensor * w = op->src[5];
    if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w)) {
        return false;
    }
    const int64_t n = op->ne[0];
    const int64_t rank = op->src[2]->ne[0];
    return n > 0 && n <= 4096 && rank > 0 && rank % 32 == 0;
}

static void ggml_cuda_internal_ctrl_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float eps;
    memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(float));
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * m = dst->src[1];
    const ggml_tensor * a = dst->src[2];
    const ggml_tensor * gain = dst->src[3];
    const ggml_tensor * forget = dst->src[4];
    const ggml_tensor * weight = dst->src[5];
    const int n = (int) dst->ne[0];
    const int rank = (int) a->ne[0];
    const int n_t = (int) dst->ne[1];
    const dim3 grid((n + 7)/8, n_t, 1);
    if (rank == 64) {
        inkling2_ctrl_gate_rows64_kernel<<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) m->data, (const float *) a->data,
            (const char *) gain->data, gain->nb[1], (const char *) forget->data, forget->nb[1],
            (float *) dst->data, n);
    } else {
        inkling2_ctrl_gate_rows_kernel<<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) m->data, (const float *) a->data,
            (const char *) gain->data, gain->nb[1], (const char *) forget->data, forget->nb[1],
            (float *) dst->data, n, rank);
    }
    inkling2_rms_weight_inplace_kernel<<<n_t, 1024, 0, ctx.stream()>>>(
        (float *) dst->data, (const float *) weight->data, n, n_t, eps);
}

// ---------------------------------------------------------------------------
// GGML_OP_MUL_MAT_ID_TB

static constexpr int TB_ROT_HEAD = 8; // words reserved for the per-tile scales

template<int NQ>
static __global__ __launch_bounds__(512, 1) void tb_rotate_kernel(
        const float * b, const float * sign, const float * q, uint32_t * out,
        int64_t b_nb1, int64_t b_nb2,
        int y_stride_words, int n_cols, int n_b, int n_tokens, int n_q, int n_h) {
    const int idx = (int) blockIdx.x;
    const int t = idx / n_b;
    const int bi = idx % n_b;
    if (t >= n_tokens) {
        return;
    }
    __shared__ float sh[4096];
    __shared__ float rot[4096];
    __shared__ uint32_t peaks[TB_ROT_HEAD];
    const float * x = (const float *) ((const char *) b + (size_t) t*b_nb2 + (size_t) bi*b_nb1);
    if constexpr (NQ > 0) {
        inkling2_rotate_shared_nq<NQ>(sh, rot, x, sign, q, n_cols, n_h);
    } else {
        inkling2_rotate_shared(sh, rot, x, sign, q, n_cols, n_q, n_h);
    }

    const int tid = (int) threadIdx.x;
    if (tid < TB_ROT_HEAD) {
        peaks[tid] = 0;
    }
    __syncthreads();
    const int lane = tid & 31;
    for (int base = 0; base < n_cols; base += (int) blockDim.x) {
        const int i = base + tid;
        const float v = i < n_cols ? fabsf(rot[i]) : 0.0f;
        const float vm = warp_reduce_max_f(v);
        if (lane == 0 && i < n_cols) {
            atomicMax(&peaks[i / 576], __float_as_uint(vm));
        }
    }
    __syncthreads();

    uint32_t * y = out + (size_t) idx*y_stride_words;
    const int n_tiles = n_cols / 576;
    if ((int) threadIdx.x < TB_ROT_HEAD) {
        const int tile = (int) threadIdx.x;
        const float peak = tile < n_tiles ? __uint_as_float(peaks[tile]) : 0.0f;
        y[tile] = __float_as_uint(peak / 127.0f);
    }
    for (int i = (int) threadIdx.x; i < n_cols/4; i += (int) blockDim.x) {
        const float peak = __uint_as_float(peaks[i/144]);
        const float inv = peak > 0.0f ? 127.0f/peak : 0.0f;
        int v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qv = __float2int_rn(rot[4*i + j]*inv);
            v[j] = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        }
        y[TB_ROT_HEAD + i] = ((uint32_t) (uint8_t) v[0]) |
                             ((uint32_t) (uint8_t) v[1] << 8) |
                             ((uint32_t) (uint8_t) v[2] << 16) |
                             ((uint32_t) (uint8_t) v[3] << 24);
    }
}

static __device__ __forceinline__ uint32_t tb_funnel(uint32_t hi, uint32_t lo, uint32_t s) {
    return __funnelshift_r(lo, hi, s);
}

static __device__ __forceinline__ uint32_t tb_mul16(uint32_t a, uint32_t b) {
    uint16_t r;
    asm("mul.lo.u16 %0, %1, %2;" : "=h"(r) : "h"((uint16_t) a), "h"((uint16_t) b));
    return (uint32_t) r;
}

// One block handles 32 consecutive rows of one (token, used-expert) vector.
// There are n_tiles warps per block; warp j decodes one 576-value tile and the
// 32 lanes read the interleaved tile words as one coalesced line. Four steps
// are decoded together from one 64-bit window slice, and the four y words are
// loaded as one 128-bit vector. The partial sums of the tiles are reduced in
// shared memory.
template<int RATE>
static __device__ __forceinline__ int tb_dot4(const uint4 & yv, uint32_t lo, uint32_t hi,
        const uint32_t * __restrict__ cb, uint32_t sign_lut, int isum) {
    uint32_t inv[4], neg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t m = tb_funnel(hi, lo, (uint32_t) ((3 - i)*RATE)) & 0xFFFFu;
        m ^= m >> 8;
        m  = tb_mul16(m, 0x88B5u);
        m ^= m >> 7;
        m  = tb_mul16(m, 0xDB2Du);
        m ^= m >> 9;
        const uint32_t c = cb[m & 1023u];
        const uint32_t mask = __shfl_sync(0xffffffffu, sign_lut, (int) ((m >> 10) & 15u));
        const uint32_t rot = ((m >> 14) & 3u)*8u;
        neg[i] = mask & 0x01010101u;
        inv[i] = __funnelshift_r(c, c, rot) ^ mask;
    }
    isum = __dp4a((int) inv[0], (int) yv.x, isum);
    isum = __dp4a((int) neg[0], (int) yv.x, isum);
    isum = __dp4a((int) inv[1], (int) yv.y, isum);
    isum = __dp4a((int) neg[1], (int) yv.y, isum);
    isum = __dp4a((int) inv[2], (int) yv.z, isum);
    isum = __dp4a((int) neg[2], (int) yv.z, isum);
    isum = __dp4a((int) inv[3], (int) yv.w, isum);
    isum = __dp4a((int) neg[3], (int) yv.w, isum);
    return isum;
}

template<int RATE>
static __device__ __forceinline__ int tb_decode_row(
        const uint32_t * __restrict__ tile,
        const uint32_t * __restrict__ yw,
        const uint32_t * __restrict__ cb,
        uint32_t sign_lut, int n_words_rt, int rate_rt, int lead_rt) {
    if (RATE == 4) {
        uint32_t w2 = __ldg(tile + 32*16);
        uint32_t w1 = __ldg(tile + 32*17);
        uint32_t w0 = __ldg(tile);
        int isum = 0;
        #pragma unroll 1
        for (int b = 0; b < 18; ++b) {
            const uint4 yv0 = *reinterpret_cast<const uint4 *>(yw + 8*b);
            const uint4 yv1 = *reinterpret_cast<const uint4 *>(yw + 8*b + 4);
            isum = tb_dot4<4>(yv0, tb_funnel(w1, w0, 16), tb_funnel(w2, w1, 16), cb, sign_lut, isum);
            isum = tb_dot4<4>(yv1, w0, w1, cb, sign_lut, isum);
            if (b < 17) {
                w2 = w1; w1 = w0;
                w0 = __ldg(tile + 32*(b + 1));
            }
        }
        return isum;
    }
    if (RATE == 6) {
        uint32_t w2 = __ldg(tile + 32*25);
        uint32_t w1 = __ldg(tile + 32*26);
        uint32_t w0 = __ldg(tile);
        int isum = 0;
        #pragma unroll 1
        for (int b = 0; b < 9; ++b) {
            const uint32_t * yb = yw + 16*b;
            isum = tb_dot4<6>(*reinterpret_cast<const uint4 *>(yb), tb_funnel(w1, w0, 8), tb_funnel(w2, w1, 8), cb, sign_lut, isum);
            w2 = w1; w1 = w0; w0 = __ldg(tile + 32*(3*b + 1));
            isum = tb_dot4<6>(*reinterpret_cast<const uint4 *>(yb + 4), tb_funnel(w1, w0, 16), tb_funnel(w2, w1, 16), cb, sign_lut, isum);
            w2 = w1; w1 = w0; w0 = __ldg(tile + 32*(3*b + 2));
            isum = tb_dot4<6>(*reinterpret_cast<const uint4 *>(yb + 8), tb_funnel(w1, w0, 24), tb_funnel(w2, w1, 24), cb, sign_lut, isum);
            isum = tb_dot4<6>(*reinterpret_cast<const uint4 *>(yb + 12), w0, w1, cb, sign_lut, isum);
            if (b < 8) {
                w2 = w1; w1 = w0; w0 = __ldg(tile + 32*(3*b + 3));
            }
        }
        return isum;
    }
    if (RATE == 8) {
        uint32_t w2 = __ldg(tile + 32*34);
        uint32_t w1 = __ldg(tile + 32*35);
        uint32_t w0 = __ldg(tile);
        int isum = 0;
        #pragma unroll 2
        for (int b = 0; b < 36; ++b) {
            const uint4 yv = *reinterpret_cast<const uint4 *>(yw + 4*b);
            isum = tb_dot4<8>(yv, w0, w1, cb, sign_lut, isum);
            if (b < 35) {
                w2 = w1; w1 = w0;
                w0 = __ldg(tile + 32*(b + 1));
            }
        }
        return isum;
    }
    const int rate = RATE > 0 ? RATE : rate_rt;
    const int n_words = RATE > 0 ? (144*RATE + 31)/32 : n_words_rt;
    const int lead = RATE > 0 ? ((RATE & 1) ? 16 : 0) : lead_rt;
    uint32_t w2 = __ldg(tile + 32*(n_words - 2));
    uint32_t w1 = __ldg(tile + 32*(n_words - 1));
    uint32_t w0 = __ldg(tile);
    uint32_t next0 = __ldg(tile + 32*min(1, n_words - 1));
    uint32_t next1 = __ldg(tile + 32*min(2, n_words - 1));
    int k = 0;
    int end = lead;
    int isum = 0;
    #pragma unroll 2
    for (int step = 0; step < 144; step += 4) {
        end += 4*rate;
        if (end > 32*(k + 1)) {
            ++k;
            w2 = w1;
            w1 = w0;
            w0 = next0;
            next0 = next1;
            next1 = __ldg(tile + 32*min(k + 2, n_words - 1));
        }
        const uint32_t shift = (uint32_t) (32*(k + 1) - end);
        const uint32_t lo = tb_funnel(w1, w0, shift);
        const uint32_t hi = tb_funnel(w2, w1, shift);
        const uint4 yv = *reinterpret_cast<const uint4 *>(yw + step);
        uint32_t inv[4], neg[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t m = tb_funnel(hi, lo, (uint32_t) ((3 - i)*rate)) & 0xFFFFu;
            m ^= m >> 8;
            m  = tb_mul16(m, 0x88B5u);
            m ^= m >> 7;
            m  = tb_mul16(m, 0xDB2Du);
            m ^= m >> 9;
            const uint32_t c = cb[m & 1023u];
            const uint32_t mask = __shfl_sync(0xffffffffu, sign_lut, (int) ((m >> 10) & 15u));
            const uint32_t rot = ((m >> 14) & 3u)*8u;
            neg[i] = mask & 0x01010101u;
            inv[i] = __funnelshift_r(c, c, rot) ^ mask;
        }
        isum = __dp4a((int) inv[0], (int) yv.x, isum);
        isum = __dp4a((int) neg[0], (int) yv.x, isum);
        isum = __dp4a((int) inv[1], (int) yv.y, isum);
        isum = __dp4a((int) neg[1], (int) yv.y, isum);
        isum = __dp4a((int) inv[2], (int) yv.z, isum);
        isum = __dp4a((int) neg[2], (int) yv.z, isum);
        isum = __dp4a((int) inv[3], (int) yv.w, isum);
        isum = __dp4a((int) neg[3], (int) yv.w, isum);
    }
    return isum;
}

static __global__ void tb_matmul_kernel(
        const uint32_t * data, const uint32_t * rotated, int64_t rotated_stride_words,
        const int32_t * ids, const int32_t * index, const float * scale, const uint32_t * codebook,
        float * dst,
        int64_t ids_nb0, int64_t ids_nb1,
        int64_t dst_nb1, int64_t dst_nb2,
        int n_cols, int n_b, int n_rows, int n_used, int n_tokens, int n_tiles) {
    __shared__ float    partial[4][32];
    __shared__ uint32_t cb[1024];
    for (int i = (int) threadIdx.x; i < 1024; i += (int) blockDim.x) {
        cb[i] = __ldg(codebook + i);
    }
    __syncthreads();

    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int t = (int) blockIdx.z;
    const int u = (int) blockIdx.y;
    const int nwarps = (int) (blockDim.x >> 5);
    const int rg = nwarps / n_tiles;
    const int tile_j = warp % n_tiles;
    const int sub = warp / n_tiles;
    if (t >= n_tokens || u >= n_used || sub >= rg) {
        return;
    }
    const int r = ((int) blockIdx.x*rg + sub)*32 + lane;
    const uint32_t sign_lut = (((uint32_t) (lane & 15)*0x00204081u) & 0x01010101u) * 0xFFu;
    const bool valid = r < n_rows;
    const int rc = min(r, n_rows - 1);
    const int rl = rc & 31;

    const int32_t a = *(const int32_t *) ((const char *) ids + (size_t) t*ids_nb1 + (size_t) u*ids_nb0);
    const int32_t first = __ldg(index + 2*a);
    const int32_t rate  = __ldg(index + 2*a + 1);
    const int n_words = (144*rate + 31) / 32;
    const int lead = (rate & 1) ? 16 : 0;
    const uint32_t * words = data + first;
    const int yvec = t*n_b + (n_b == 1 ? 0 : u);
    const uint32_t * y = rotated + (size_t) yvec*rotated_stride_words;

    const uint32_t * tile = words + ((size_t) (rc >> 5)*n_tiles + tile_j)*n_words*32 + rl;
    const uint32_t * yw = y + TB_ROT_HEAD + tile_j*144;
    int isum;
    switch (rate) {
        case 4: isum = tb_decode_row<4>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
        case 5: isum = tb_decode_row<5>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
        case 6: isum = tb_decode_row<6>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
        case 7: isum = tb_decode_row<7>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
        case 8: isum = tb_decode_row<8>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
        default: isum = tb_decode_row<0>(tile, yw, cb, sign_lut, n_words, rate, lead); break;
    }

    partial[warp][lane] = (float) isum * __uint_as_float(__ldg(y + tile_j));
    __syncthreads();
    if (tile_j == 0 && valid) {
        const int base = sub*n_tiles;
        float sum = partial[base][lane];
        for (int j = 1; j < n_tiles; ++j) {
            sum += partial[base + j][lane];
        }
        const float sr = __ldg(scale + (size_t) a*n_rows + rc);
        *(float *) ((char *) dst + (size_t) t*dst_nb2 + (size_t) u*dst_nb1 + (size_t) rc*sizeof(float)) = sum*sr;
    }
}

bool ggml_cuda_mul_mat_id_tb_supported(const ggml_tensor * op) {
    if (op == nullptr || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    const ggml_tensor * data     = op->src[0];
    const ggml_tensor * b        = op->src[1];
    const ggml_tensor * ids      = op->src[2];
    const ggml_tensor * index    = op->src[3];
    const ggml_tensor * scale    = op->src[4];
    const ggml_tensor * codebook = op->src[5];
    const ggml_tensor * rot_sign = op->src[6];
    const ggml_tensor * rot_q    = op->src[7];
    if (!data || !b || !ids || !index || !scale || !codebook || !rot_sign || !rot_q) {
        return false;
    }
    if (data->type != GGML_TYPE_I32 || index->type != GGML_TYPE_I32 || codebook->type != GGML_TYPE_I32 ||
        b->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        rot_sign->type != GGML_TYPE_F32 || rot_q->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(data) || !ggml_is_contiguous(index) || !ggml_is_contiguous(scale) ||
        !ggml_is_contiguous(codebook) || !ggml_is_contiguous(rot_sign) || !ggml_is_contiguous(rot_q)) {
        return false;
    }
    const int64_t n_cols = b->ne[0];
    const int64_t n_q = rot_q->ne[0];
    if (n_cols <= 0 || n_cols > 2304 || n_cols % 576 != 0 || n_q < 1 || n_q > 9 ||
        rot_q->ne[1] != n_q || n_cols % n_q != 0) {
        return false;
    }
    const int64_t n_tiles_chk = n_cols / 576;
    if (n_tiles_chk > 4 || 4 % n_tiles_chk != 0) {
        return false;
    }
    const int64_t n_h = n_cols / n_q;
    if ((n_h & (n_h - 1)) != 0) {
        return false;
    }
    if (ids->ne[1] != b->ne[2] || b->ne[3] != 1 || (b->ne[1] != 1 && b->ne[1] != ids->ne[0])) {
        return false;
    }
    return index->ne[0] == 2 && scale->ne[1] == index->ne[1] && ids->ne[0] > 0;
}

void ggml_cuda_op_mul_mat_id_tb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * data     = dst->src[0];
    const ggml_tensor * b        = dst->src[1];
    const ggml_tensor * ids      = dst->src[2];
    const ggml_tensor * index    = dst->src[3];
    const ggml_tensor * scale    = dst->src[4];
    const ggml_tensor * codebook = dst->src[5];
    const ggml_tensor * rot_sign = dst->src[6];
    const ggml_tensor * rot_q    = dst->src[7];

    const int n_cols   = (int) b->ne[0];
    const int n_b      = (int) b->ne[1];
    const int n_rows   = (int) dst->ne[0];
    const int n_used   = (int) ids->ne[0];
    const int n_tokens = (int) ids->ne[1];
    const int n_tiles  = n_cols / 576;
    const int n_q      = (int) rot_q->ne[0];
    const int n_h      = n_cols / n_q;

    const int y_stride_words = TB_ROT_HEAD + n_cols/4;
    ggml_cuda_pool_alloc<uint32_t> rotated_alloc(ctx.pool(), (size_t) y_stride_words*n_b*n_tokens);
    uint32_t * rotated = rotated_alloc.get();

    if (n_q == 9) {
        tb_rotate_kernel<9><<<n_b*n_tokens, 512, 0, ctx.stream()>>>(
            (const float *) b->data, (const float *) rot_sign->data, (const float *) rot_q->data,
            rotated, b->nb[1], b->nb[2], y_stride_words, n_cols, n_b, n_tokens, n_q, n_h);
    } else if (n_q == 3) {
        tb_rotate_kernel<3><<<n_b*n_tokens, 512, 0, ctx.stream()>>>(
            (const float *) b->data, (const float *) rot_sign->data, (const float *) rot_q->data,
            rotated, b->nb[1], b->nb[2], y_stride_words, n_cols, n_b, n_tokens, n_q, n_h);
    } else {
        tb_rotate_kernel<0><<<n_b*n_tokens, 512, 0, ctx.stream()>>>(
            (const float *) b->data, (const float *) rot_sign->data, (const float *) rot_q->data,
            rotated, b->nb[1], b->nb[2], y_stride_words, n_cols, n_b, n_tokens, n_q, n_h);
    }

    const int row_groups = 4 / n_tiles;
    const int rows_per_block = 32*row_groups;
    const dim3 grid((n_rows + rows_per_block - 1)/rows_per_block, n_used, n_tokens);
    tb_matmul_kernel<<<grid, 128, 0, ctx.stream()>>>(
        (const uint32_t *) data->data, rotated, y_stride_words,
        (const int32_t *) ids->data, (const int32_t *) index->data,
        (const float *) scale->data, (const uint32_t *) codebook->data,
        (float *) dst->data,
        ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
        n_cols, n_b, n_rows, n_used, n_tokens, n_tiles);
}

// ---------------------------------------------------------------------------
// registry

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
        (int) ggml_nelements(ids), (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4]);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(host);
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, in any case
// result: I32 [1], that number
// the copy and the call run on a side stream next to the nodes after the op, until a node takes the result
// the function is called by the thread that queues the graph or waits for the backend, which has the threads of the application to compute:
// the stream waits for it on a thread of the CUDA runtime. If no thread comes in time, e.g. because it waits for the device
// in some other way, that thread calls the function
// the thread of the runtime spins while it waits: an application is slowed down by it when its own threads or other programs
// use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS 64
#define CUDA_HOST_CALL_TIMEOUT_MS 100

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

// one block, the arguments are small
static __global__ void host_call_store(const host_call_args args, char * host_ptr, int32_t * dst_ptr) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (count > 0) {
        int64_t offset = CUDA_HOST_CALL_ARGS;
        for (int a = 0; a < args.n; ++a) {
            const char * s = args.data[a];
            char       * d = host + offset;
            if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                    ((int4 *) d)[i] = ((const int4 *) s)[i];
                }
            } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                    ((int32_t *) d)[i] = ((const int32_t *) s)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                    d[i] = s[i];
                }
            }
            offset += (args.size[a] + 63) & ~(int64_t) 63;
        }
    }

    if (threadIdx.x == 0) {
        dst[0]            = count;
        *(int32_t *) host = count;
    }

    // the host reads the memory after the kernel
    __threadfence_system();
}

static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    req->fn(req->user);
    req->n_served.fetch_add(1);
}

// call the function of the host call that waits for it, if any
static void host_call_serve(ggml_cuda_internal_async & as) {
    ggml_cuda_internal_async::host_request * req = as.pending.exchange(nullptr);
    if (req != nullptr) {
        host_call_run(req);
    }
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

// on a thread of the CUDA runtime, one call at a time: they are on one stream
static void CUDART_CB host_call_gate(void * data) {
    ggml_cuda_internal_async::host_request * req = (ggml_cuda_internal_async::host_request *) data;

    const int64_t n = req->n_served.load();
    req->as->pending.store(req);

    // the wait yields only now and then: a loop of yields is a loop of system calls, and those slow down the thread that computes
    // on the other logical CPU of the core
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 1; req->n_served.load() == n; ++i) {
        if (i % 1024 != 0) {
            host_call_relax();
            continue;
        }
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(CUDA_HOST_CALL_TIMEOUT_MS)) {
            ggml_cuda_internal_async::host_request * expected = req;
            if (req->as->pending.compare_exchange_strong(expected, nullptr)) {
                host_call_run(req);
            }
        }
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

static bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    ggml_cuda_internal_async::host_request * req = nullptr;
    for (const auto & r : as.requests) {
        if (r->fn == fn && r->user == user) {
            req = r.get();
        }
    }
    if (req == nullptr) {
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        req = as.requests.back().get();
        req->as   = &as;
        req->fn   = fn;
        req->user = user;
    }

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // without a capture, the function is called before the call joins
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    int64_t n_served = -1;
    if (capture == cudaStreamCaptureStatusNone) {
        n_served = req->n_served.load() + 1;
        for (const auto & w : as.waits) {
            n_served += w.first == req && w.second >= 0;
        }
    }
    as.calls.push_back(dst);
    as.waits.emplace_back(req, n_served);

    // a plain launch: the kernel must not start before the function of the call before it has returned
    host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));

#if CUDART_VERSION >= 13040
    // cudaLaunchHostFunc_v2 needs a CUDA 13.1 driver (cuLaunchHostFunc_v13010), and the driver can be older than the toolkit
    if (ggml_cuda_info().driver_version >= 13010) {
        // the runtime spins while it waits for the copy, the function starts a few us earlier than with cudaLaunchHostFunc
        CUDA_CHECK(cudaLaunchHostFunc_v2(side, host_call_gate, req, cudaHostTaskSpinWait));
        return;
    }
#endif // CUDART_VERSION >= 13040
    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_gate, req));
}

// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += host[k*ne0 + i];
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one element per row of x: the host memory has the rows with an element >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0]/4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    } else {
        ggml_cuda_kernel_launch(host_add<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // the thread that queues the graph calls the functions of its host calls
    host_call_serve(as);

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);

            // the functions are called before the nodes after this one: such a node may wait for the stream (e.g. a MUL_MAT_ID that reads
            // its ids on the host), and the function of a call that the stream waits for would not be called then
            for (const auto & w : as.waits) {
                while (w.first->n_served.load() < w.second) {
                    host_call_serve(as);
                }
            }
            as.calls.clear();
            as.waits.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return;
    }
    while (cudaStreamQuery(ctx.stream()) == cudaErrorNotReady) {
        host_call_serve(as);
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

void ggml_cuda_internal_async_reorder(ggml_cgraph * cgraph) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CACHE_OVERLAP");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || cgraph == nullptr || cgraph->n_nodes <= 1) {
        return;
    }

    auto base_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    auto is_async_op = [](const ggml_tensor * t, const char * target) {
        const char * id = ggml_internal_op_id(t);
        return id != nullptr && strcmp(id, target) == 0;
    };

    auto reads_any = [](const ggml_tensor * node, const std::vector<const ggml_tensor *> & open) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
                if (std::find(open.begin(), open.end(), src) != open.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    auto is_mutating_op = [](const ggml_tensor * t) {
        if (t->op == GGML_OP_CPY || t->op == GGML_OP_SET || t->op == GGML_OP_SET_ROWS ||
            t->op == GGML_OP_FILL || t->op == GGML_OP_CUSTOM || t->op == GGML_OP_NONE) {
            return true;
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return true; // in-place op
        }
        return false;
    };

    std::vector<const ggml_tensor *> open_fills;
    std::vector<const ggml_tensor *> open_calls;

    int i = 0;
    while (i < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            i++;
            continue;
        }
        if (cache_is_fill(node)) {
            open_fills.push_back(node);
            i++;
            continue;
        }
        if (is_async_op(node, "ggml_internal_host_call")) {
            open_calls.push_back(node);
            i++;
            continue;
        }

        const bool joins_fill = !open_fills.empty() && reads_any(node, open_fills);
        const bool joins_call = !open_calls.empty() && reads_any(node, open_calls);
        if (!joins_fill && !joins_call) {
            i++;
            continue;
        }

        // node at index i is the first compute node that joins an open fill or host call.
        // Scan forward past i for an independent pure parallel branch (e.g. MoE shared expert FFN)
        // that merges back into the blocked chain, and hoist its backward slice to just before i.
        constexpr int max_lookahead = 64;
        const int scan_end = std::min(cgraph->n_nodes, i + max_lookahead);

        std::unordered_set<const ggml_tensor *> blocked;
        std::unordered_set<const ggml_tensor *> cand_set;
        std::unordered_set<const ggml_tensor *> mutated_bases;
        std::vector<int> cand_indices;
        const ggml_tensor * merge_node = nullptr;

        auto mark_mutated = [&](const ggml_tensor * t) {
            if (const ggml_tensor * b = base_tensor(t)) {
                mutated_bases.insert(b);
            }
        };

        blocked.insert(node);
        if (is_mutating_op(node)) {
            mark_mutated(node);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                mark_mutated(node->src[j]);
            }
        }

        for (int k = i + 1; k < scan_end; ++k) {
            ggml_tensor * cand = cgraph->nodes[k];
            if (is_async_op(cand, "ggml_internal_cache_assign") ||
                cache_is_fill(cand) ||
                is_async_op(cand, "ggml_internal_cache_book") ||
                is_async_op(cand, "ggml_internal_host_call")) {
                break;
            }

            if (is_mutating_op(cand)) {
                blocked.insert(cand);
                mark_mutated(cand);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    mark_mutated(cand->src[j]);
                }
                continue;
            }

            bool can_hoist = (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (can_hoist &&
                ((!open_fills.empty() && reads_any(cand, open_fills)) ||
                 (!open_calls.empty() && reads_any(cand, open_calls)))) {
                can_hoist = false;
            }
            if (can_hoist && cand->view_src != nullptr) {
                if (blocked.count(cand->view_src) || mutated_bases.count(base_tensor(cand->view_src))) {
                    can_hoist = false;
                }
            }
            for (int j = 0; j < GGML_MAX_SRC && can_hoist; ++j) {
                const ggml_tensor * s = cand->src[j];
                if (s == nullptr) {
                    continue;
                }
                if (blocked.count(s) || mutated_bases.count(base_tensor(s))) {
                    can_hoist = false;
                }
            }

            if (can_hoist) {
                cand_indices.push_back(k);
                cand_set.insert(cand);
            } else {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cand->src[j] != nullptr && cand_set.count(cand->src[j])) {
                        merge_node = cand;
                        break;
                    }
                }
                if (merge_node != nullptr) {
                    break;
                }
                blocked.insert(cand);
            }
        }

        if (merge_node != nullptr && !cand_indices.empty()) {
            // Keep only the backward slice of cand_set that feeds merge_node.
            std::unordered_set<const ggml_tensor *> needed;
            std::vector<const ggml_tensor *> stack;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (merge_node->src[j] != nullptr && cand_set.count(merge_node->src[j])) {
                    if (needed.insert(merge_node->src[j]).second) {
                        stack.push_back(merge_node->src[j]);
                    }
                }
            }
            while (!stack.empty()) {
                const ggml_tensor * cur = stack.back();
                stack.pop_back();
                if (cur->view_src != nullptr && cand_set.count(cur->view_src) && needed.insert(cur->view_src).second) {
                    stack.push_back(cur->view_src);
                }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cur->src[j] != nullptr && cand_set.count(cur->src[j]) && needed.insert(cur->src[j]).second) {
                        stack.push_back(cur->src[j]);
                    }
                }
            }

            std::vector<int> hoist_indices;
            bool has_compute = false;
            for (int idx : cand_indices) {
                const ggml_tensor * t = cgraph->nodes[idx];
                if (needed.count(t)) {
                    hoist_indices.push_back(idx);
                    if (!ggml_cuda_is_view_or_noop(t)) {
                        has_compute = true;
                    }
                }
            }

            if (has_compute && !hoist_indices.empty()) {
                const int end = hoist_indices.back() + 1;
                std::vector<ggml_tensor *> reordered;
                reordered.reserve(end - i);
                size_t hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        reordered.push_back(cgraph->nodes[idx]);
                        hi++;
                    }
                }
                hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        hi++;
                    } else {
                        reordered.push_back(cgraph->nodes[idx]);
                    }
                }
                std::copy(reordered.begin(), reordered.end(), cgraph->nodes + i);
                i += (int) hoist_indices.size();
            }
        }

        if (joins_fill) {
            open_fills.clear();
        }
        if (joins_call) {
            open_calls.clear();
        }
        i++;
    }
#else
    GGML_UNUSED(cgraph);
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",       ggml_cuda_internal_saxpy_supported,       ggml_cuda_internal_saxpy },
    { "ggml_internal_qsa_tail_mask", ggml_cuda_internal_qsa_tail_mask_supported, ggml_cuda_internal_qsa_tail_mask },
    { "ggml_internal_qsa_body_mask", ggml_cuda_internal_qsa_body_mask_supported, ggml_cuda_internal_qsa_body_mask },
    { "ggml_inkling2_mix",         ggml_cuda_internal_mix_supported,         ggml_cuda_internal_mix },
    { "ggml_inkling2_situ",        ggml_cuda_internal_situ_supported,        ggml_cuda_internal_situ },
    { "ggml_inkling2_conv",        ggml_cuda_internal_conv_supported,        ggml_cuda_internal_conv },
    { "ggml_inkling2_gate",        ggml_cuda_internal_gate_supported,        ggml_cuda_internal_gate },
    { "ggml_inkling2_rot",         ggml_cuda_internal_rot_supported,         ggml_cuda_internal_rot },
    { "ggml_inkling2_nf",          ggml_cuda_internal_nf_supported,          ggml_cuda_internal_nf },
    { "ggml_inkling2_nf_split",    ggml_cuda_internal_nf_split_supported,    ggml_cuda_internal_nf_split },
    { "ggml_inkling2_sigmul",      ggml_cuda_internal_sigmul_supported,      ggml_cuda_internal_sigmul },
    { "ggml_inkling2_unsort",      ggml_cuda_internal_unsort_supported,      ggml_cuda_internal_unsort },
    { "ggml_inkling2_bias",        ggml_cuda_internal_bias_supported,        ggml_cuda_internal_bias },
    { "ggml_inkling2_clip",        ggml_cuda_internal_clip_supported,        ggml_cuda_internal_clip },
    { "ggml_inkling2_clip_qk",     ggml_cuda_internal_clip_qk_supported,     ggml_cuda_internal_clip_qk },
    { "ggml_inkling2_ctrl_down",   ggml_cuda_internal_ctrl_down_supported,   ggml_cuda_internal_ctrl_down },
    { "ggml_inkling2_ctrl_gate",   ggml_cuda_internal_ctrl_gate_supported,   ggml_cuda_internal_ctrl_gate },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
    { "ggml_internal_lastkv_attn",  ggml_cuda_internal_lastkv_attn_supported,  ggml_cuda_internal_lastkv_attn  },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign },
    { "ggml_internal_cache_book",   ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book   },
    { "ggml_internal_cache_fill",   ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill   },
    { "ggml_internal_host_call",    ggml_cuda_internal_host_call_supported,    ggml_cuda_internal_host_call    },
    { "ggml_internal_host_add",     ggml_cuda_internal_host_add_supported,     ggml_cuda_internal_host_add     },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
