#pragma once

#include <cstdint>
#include <string>

struct jev_codec;

struct jev_codec_params {
    std::string codec_gguf;   // jeveration-codec.gguf
    std::string clip_dir;     // directory with vocab.json and merges.txt (CLIP BPE tokenizer)
    int  n_gpu_layers = 99;   // > 0: use a CUDA backend when present, else CPU
    int  n_threads = 4;
};

jev_codec * jev_codec_load(const jev_codec_params & p, std::string & err);
void        jev_codec_free(jev_codec * c);

// CLIP text tower: text -> [77, 768] float, row-major (token-major)
bool jev_codec_text_guidance(jev_codec * c, const char * text, float * out_77x768, std::string & err);

// T2I decoder: 128 codes (0..8191) + decoder text -> RGB uint8 512x512x3 (row-major, HWC)
bool jev_codec_decode(jev_codec * c, const int32_t * codes, const char * text, uint8_t * out_rgb, std::string & err);

// i2i decoder (source decoder): codes + text + task id (1 hed, 2 depth, 3 colorize, 4 style) + source rgb uint8 512x512x3
bool jev_codec_decode_source(jev_codec * c, const int32_t * codes, const char * text, int task,
                             const uint8_t * src_rgb, uint8_t * out_rgb, std::string & err);
