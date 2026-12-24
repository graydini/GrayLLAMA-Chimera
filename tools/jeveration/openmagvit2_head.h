// Open-MAGVIT2 image head: Jeveration image-head features u [128, 2048] ->
// Open-MAGVIT2 LFQ codes [1024] (18 sign bits per token).
#pragma once

#include <cstdint>
#include <string>

struct ggml_backend;
typedef struct ggml_backend * ggml_backend_t;

// weights_path: raw little-endian file written by conversion/jeveration_openmagvit2_head.py
bool omv2_head_generate(ggml_backend_t backend, const std::string & weights_path,
                        const float * u_128x2048, int32_t * out_codes_1024, std::string & err);
