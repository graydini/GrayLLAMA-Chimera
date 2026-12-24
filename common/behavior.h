#pragma once

// Runtime behaviour maps: contrastive per-layer directions that project unwanted reply habits
// (reasoning loops, assistant boilerplate, emoji) out of the residual stream. Built on the
// same projection control-vector path as the freeweights decensor.

#include "llama.h"

#include <string>
#include <vector>

struct common_behavior_params {
    std::string cache_dir;        // optional cache directory override
    std::string chat_template;    // optional chat template override
    float       strength = 0.35f;  // projection strength
    int32_t     layer_start = -1; // 1-based inclusive; <= 0 = auto
    int32_t     layer_end   = -1; // 1-based inclusive; <= 0 = auto
};

// Fixed order used everywhere (server task, UI, composition).
inline const char * const * common_behavior_kind_names() {
    static const char * const k_names[] = { "loop", "boilerplate", "emoji" };
    return k_names;
}
inline int32_t common_behavior_kind_count() {
    return 3;
}
bool common_behavior_valid_kind(const std::string & kind);

// Collect (extracting and caching on a miss) the direction maps for the given kinds.
// out layout: [n_layer-1][n_embd * n_dir] where n_dir = number of valid kinds; returns n_dir
// (0 when kinds is empty or on failure, with a log message).
int32_t common_behavior_collect(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const std::vector<std::string> & kinds,
        const common_behavior_params & params,
        std::vector<float> & out);

// Clear the projection (kinds empty) or compose and apply the given kinds to the context.
bool common_behavior_apply(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const std::vector<std::string> & kinds,
        const common_behavior_params & params);
