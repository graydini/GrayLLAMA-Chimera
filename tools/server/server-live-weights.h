#pragma once

#include "server-common.h"

#include <memory>
#include <string>

struct llama_model;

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

private:
    struct impl;
    std::unique_ptr<impl> p;
};
