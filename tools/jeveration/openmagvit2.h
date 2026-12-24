// Native Open-MAGVIT2 tokenizer (encoder + decoder) on ggml.
//
// Model: Open-MAGVIT2-Tokenizer-256-resolution, imagenet_256_L.ckpt EMA weights.
// Convolutional 16x encoder/decoder with lookup-free quantization (LFQ): each
// token is the sign of 18 channels (implicit 2^18 codebook, no table).  At
// 512x512 the latent is 32x32 = 1024 tokens.
#pragma once

#include <cstdint>
#include <string>

struct omv2;

struct omv2_params {
    std::string gguf;      // openmagvit2-tokenizer.gguf
    int n_gpu_layers = 0;  // > 0: use a CUDA backend when present, else CPU
    int n_threads = 4;
};

omv2 * omv2_load(const omv2_params & p, std::string & err);
void   omv2_free(omv2 * m);

int    omv2_image_size(const omv2 * m);
int    omv2_tokens(const omv2 * m);

// RGB uint8 512x512x3 (row-major, HWC) -> 1024 LFQ codes (0..262143, channel 0 is bit 0).
bool   omv2_encode(omv2 * m, const uint8_t * rgb, int32_t * codes, std::string & err);

// 1024 LFQ codes -> RGB uint8 512x512x3 (row-major, HWC).
bool   omv2_decode(omv2 * m, const int32_t * codes, uint8_t * rgb, std::string & err);
