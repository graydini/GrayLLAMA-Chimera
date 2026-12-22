#pragma once

#include <cstdint>
#include <string>

struct jev_engine;
struct llama_model;
struct mtmd_context;

struct jev_dense_info {
    uint32_t seg_class_mask = 0; // bit i set when NYU13 class i occurs in the segmentation
    float depth_min = 0.0f;      // meters
    float depth_max = 0.0f;      // meters
};

struct jev_engine_params {
    std::string head_gguf;      // jeveration-head.gguf
    std::string codec_gguf;     // jeveration-codec.gguf
    std::string clip_dir;       // CLIP tokenizer dir (vocab.json, merges.txt)
    std::string backbone_gguf;  // any llama.cpp GGUF (used when shared_model is null)
    std::string lora_gguf;      // optional jeveration-lora.gguf adapter
    std::string bridge_gguf;    // optional jeveration-bridge.gguf for a different hidden width
    llama_model * shared_model = nullptr; // run on an already loaded llama.cpp model; not owned
    mtmd_context * mctx = nullptr;       // llama-server's vision projector for image-input tasks; not owned
    int n_gpu_layers = 99;
    int n_threads = 4;
    int n_ctx = 2048;
};

jev_engine * jev_engine_load(const jev_engine_params & p, std::string & err);
void         jev_engine_free(jev_engine * e);

// Text to image: prompt -> RGB uint8 512*512*3 (row-major, HWC). Returns the 128 codes too.
// keep_tokens=true appends to the engine KV cache and leaves the Jeveration tokens there
// (later kept requests attend to them); false clears the KV cache after the request.
bool jev_engine_t2i(jev_engine * e, const char * prompt, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, bool keep_tokens, std::string & err);

// Image to image: the instruction + prepared source RGB 512*512*3 (row-major, HWC) -> RGB 512*512*3.
// decoder_text and decoder_task_id feed the source decoder (1 hed, 2 depth, 3 colorize, 4 style).
bool jev_engine_i2i(jev_engine * e, const char * instruction, const char * decoder_text, int decoder_task_id,
                    const uint8_t * src_rgb, uint64_t seed, uint8_t * out_rgb, int32_t * out_codes, bool keep_tokens, std::string & err);

// Number of tokens currently retained in the engine's KV cache (0 after a reference-only request).
int  jev_engine_kv_tokens(const jev_engine * e);
void jev_engine_clear_kv(jev_engine * e);

// Dense prediction: task is "seg", "depth" or "normal"; rgb is the picture in the task's output size w*h*3.
// out_rgb is the rendered view w*h*3 (segmentation colours blended with the picture, depth ramp, normals).
bool jev_engine_dense(jev_engine * e, const char * task, const char * instruction,
                      const uint8_t * rgb, int w, int h, uint8_t * out_rgb, jev_dense_info & info, std::string & err);

// Debug / verification helpers (used by the standalone test).
bool jev_engine_head_logits(jev_engine * e, const float * hq_128x2560, const float * state_128x64,
                            float t, float * out_logits_128x8192, std::string & err);
bool jev_engine_tail_embed(jev_engine * e, const float * state_128x64, float t,
                           float * out_tail_128x2560, std::string & err);
bool jev_engine_sample_state(jev_engine * e, uint64_t seed, float * out_state_128x64, float & out_t, std::string & err);
