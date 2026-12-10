#include "moe-weighted-reduction.cuh"

// One token, n_expert_used experts of n_embd each, reduced into n_embd outputs.
// gf104: the old form gave every thread one column and looped over the experts, so
// each thread sat on an 8-deep chain of dependent loads and the grid was only
// n_embd/256 blocks (8 for n_embd=2048) - ~44 us for 64 KiB. Here the experts of a
// column are spread over LANES threads, so every thread issues a single independent
// load and the reduction is a warp shuffle: ~1 memory latency instead of 8 serial ones.
#define MOE_WR_LANES 8
#define MOE_WR_VEC   4

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int lane = threadIdx.x;                       // expert within the group
    const int col  = (blockIdx.x * blockDim.y + threadIdx.y) * MOE_WR_VEC;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) blockIdx.y * n_expert_used;
    float sum[MOE_WR_VEC] = {0.0f, 0.0f, 0.0f, 0.0f};

    // independent loads: one expert per lane, no dependency between iterations
    for (int expert = lane; expert < n_expert_used; expert += MOE_WR_LANES) {
        const uint64_t row   = first_row + expert;
        const float    w     = weights[row];
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float4   v     = *reinterpret_cast<const float4 *>(experts + row * n_embd + col);
        const float    c     = w * scale;
        sum[0] = fmaf(v.x, c, sum[0]);
        sum[1] = fmaf(v.y, c, sum[1]);
        sum[2] = fmaf(v.z, c, sum[2]);
        sum[3] = fmaf(v.w, c, sum[3]);
    }

    // reduce across the lanes holding this column's experts
#pragma unroll
    for (int off = MOE_WR_LANES / 2; off > 0; off >>= 1) {
        sum[0] += __shfl_down_sync(0xffffffffu, sum[0], off);
        sum[1] += __shfl_down_sync(0xffffffffu, sum[1], off);
        sum[2] += __shfl_down_sync(0xffffffffu, sum[2], off);
        sum[3] += __shfl_down_sync(0xffffffffu, sum[3], off);
    }

    if (lane == 0) {
        float4 out = make_float4(sum[0], sum[1], sum[2], sum[3]);
        *reinterpret_cast<float4 *>(dst + blockIdx.y * n_embd + col) = out;
    }
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int cols_per_block = 32;
    const dim3 threads(MOE_WR_LANES, cols_per_block, 1);
    const int64_t ncols = (n_embd / MOE_WR_VEC + cols_per_block - 1) / cols_per_block;
    const dim3 blocks((unsigned) ncols, (unsigned) n_tokens, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    GGML_ASSERT(n_embd % MOE_WR_VEC == 0);

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
