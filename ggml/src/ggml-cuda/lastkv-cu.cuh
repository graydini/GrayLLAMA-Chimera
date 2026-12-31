#pragma once

#include "common-context.cuh"

bool ggml_cuda_internal_lastkv_attn_supported(const ggml_tensor * op);
void ggml_cuda_internal_lastkv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
