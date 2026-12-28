#include "internal-ops.cuh"
#include "convert.cuh"

#include <cstring>
#include <cstdio>
#include <cstdlib>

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
