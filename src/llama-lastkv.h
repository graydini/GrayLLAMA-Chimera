#pragma once

#include "llama.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// Packed per-consumer-layer LastKV adapter weights (all F32, contiguous on device).
struct llama_lastkv_layer {
    ggml_tensor * adapter  = nullptr; // optional packed adapter weights
    ggml_tensor * alpha_k  = nullptr; // optional [Hkv] blend gate values
    ggml_tensor * alpha_v  = nullptr; // optional [Hkv] blend gate values
    int32_t adapter_mode   = 0;       // 0 = identity, 1 = per-head m_k/m_v, 2 = cross-head
    int32_t dyn_rank       = 0;
    int32_t gated_dyn      = 0;
};

struct llama_lastkv_state {
    int32_t mode         = 0;    // 0 = sliding_1c, 1 = blend, 2 = sliding_1c_blend_1c
    int32_t chunk_size   = 1024;
    int32_t sink_tokens  = 0;
    int32_t donor_layer  = 0;
    int32_t n_q_heads    = 0;
    int32_t n_kv_heads   = 0;
    int32_t head_dim     = 0;

    // consumer layer -> donor layer, indexed by layer id (-1 for donor layers)
    std::vector<int32_t> consumer_to_donor;
    // adapter state indexed by layer id
    std::vector<llama_lastkv_layer> layers;

    std::vector<ggml_context_ptr>       ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    bool has_adapters = false;
};

// Build LastKV state for one context. Throws std::runtime_error on invalid config.
std::unique_ptr<llama_lastkv_state> llama_lastkv_state_create(
        const llama_model & model,
        const llama_lastkv_params & params);
