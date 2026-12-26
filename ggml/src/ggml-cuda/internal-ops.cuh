#include "common.cuh"

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_mul_mat_id_tb_supported(const ggml_tensor * op);
void ggml_cuda_op_mul_mat_id_tb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
