// Native Teveration-2 single-file runtime for GrayLLAMA-Chimera.
//
// A Teveration-2.gguf holds the backbone, LoRA adapter, image head/decoder/CLIP
// text tower and vision tower in one file (metadata "single.version"). When the
// active llama-server model is such a file, /generate uses this engine and the
// separate Jeveration head/codec/CLIP/LoRA/bridge/mmproj parts are toggled off.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
struct tev_engine;

struct tev_single_info {
    uint64_t backbone_size = 0;
    uint64_t adapter_size = 0;
    uint64_t image_size = 0;
    uint64_t mmproj_size = 0;
    bool has_backbone = false;
    bool has_adapter = false;
    bool has_image = false;
    bool has_mmproj = false;
};

// True when the GGUF has single.version (a Teveration one-file model). Fills part sizes when info is not null.
bool tev_is_single_file(const std::string & path, tev_single_info * info = nullptr);

struct tev_engine_params {
    std::string model_path;              // the Teveration single-file GGUF
    llama_model * shared_model = nullptr; // optional: llama-server's already loaded backbone; not owned
    int n_gpu_layers = 99;
    int n_threads = 4;
    bool use_gpu = true;
};

struct tev_dense_result {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> seg;        // class index per pixel
    std::vector<float> depth;        // meters, width * height
    std::vector<float> normal;       // unit vectors, width * height * 3
    std::vector<std::string> classes; // names of the segmentation classes
};

tev_engine * tev_engine_load(const tev_engine_params & p, std::string & err);
void         tev_engine_free(tev_engine * e);
bool         tev_engine_has_vision(const tev_engine * e);
std::string  tev_engine_backend_name(const tev_engine * e);

// Text to image: prompt -> 512x512 RGB (row-major, HWC). Returns the 128 codes too.
bool tev_engine_t2i(tev_engine * e, const char * prompt, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, std::string & err);

// Image to image: raw RGB source (any size), task name from metadata, optional caption.
// out_prepared_rgb (optional) receives the 512x512 source after Teveration's own preprocessing.
bool tev_engine_i2i(tev_engine * e, const char * task, const char * caption,
                    const uint8_t * src_rgb, int w, int h, uint64_t seed,
                    uint8_t * out_rgb, int32_t * out_codes, uint8_t * out_prepared_rgb, std::string & err);

// Dense prediction: RGB picture (any size) -> segmentation, depth and normals at the picture size.
bool tev_engine_dense(tev_engine * e, const uint8_t * rgb, int w, int h,
                      tev_dense_result & out, std::string & err);
