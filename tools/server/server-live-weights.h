#pragma once

#include "server-common.h"

#include <memory>
#include <string>

struct llama_model;
struct llama_context;

// Live weight editing for the running model: reads and writes the model's
// weights directly in the Vulkan device memory mapping that backs the
// loaded tensors. No reload, no shadow copy, and the GGUF file is never
// written to.
class server_live_weights {
public:
    server_live_weights();
    ~server_live_weights();

    // Drop all cached tensor, file and undo state (model unloaded/replaced).
    void reset_state();

    // Handle one request. `request` is a JSON object with an "action" field:
    //   state | tensors | read | op | restore | undo
    // Throws std::runtime_error on any failure.
    json handle(const json & request, llama_model * model, const std::string & model_path);

    // Layer-stop debugger (direct HTTP controls; callback holds the running main loop)
    json debug_arm(llama_context * ctx, int64_t layer, int64_t timeout_ms);
    json debug_disarm(llama_context * ctx);
    json debug_state();
    json debug_edit(int64_t index, double value);
    json debug_step();
    json debug_continue();
    json debug_skip_layer();
    void debug_on_decode_end(llama_context * ctx);

private:
    struct impl;
    std::unique_ptr<impl> p;
};
