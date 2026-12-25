#pragma once

#include "traits.h"
#include "ggml.h"

// GGML internal header

// fork: CPU_REPACK for T3_2, T3_4, U9_2 and U27_1 (16-row groups, AVX-512 BW + VNNI builds). The traits of a tensor of
// one of these types that the layout fits (ne[0] % 128 == 0, ne[1] % 16 == 0), or nullptr.
const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur);
