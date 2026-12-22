#pragma once

#include "server-http.h"

#include <memory>
#include <string>

struct common_params;
struct llama_model;
struct mtmd_context;

// Native Jeveration image generation served by llama-server itself.
// The backbone is the llama_model already loaded by llama-server (the same GGUF the
// router selected for chat); the Jeveration head/codec run as ggml graphs and the
// adapter is loaded into a dedicated llama_context from that shared model. Image input
// tasks use the server's loaded multimodal projector (mtmd_context).
std::unique_ptr<server_http_res> server_jeveration_generate(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name,
        const std::string & body);

std::unique_ptr<server_http_res> server_jeveration_backends(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name);

std::unique_ptr<server_http_res> server_jeveration_load(
        const common_params & params,
        llama_model * model,
        mtmd_context * mctx,
        const std::string & model_name,
        const std::string & body);

// Called by the server before model loading: for a Teveration single-file model this
// disables a separate --mmproj (the file carries its own vision tower) and sets the
// adapter MMQ fallback before the first backbone warmup/matmul.
void server_jeveration_prepare_model(common_params & params, const std::string & model_name);

// Add the Jeveration GPU engine footprint to the memory-fit target for the CUDA
// device it will use, so automatic context fitting leaves room for it on any backbone.
void server_jeveration_reserve_gpu_memory(common_params & params, const std::string & model_name);

void server_jeveration_shutdown();
