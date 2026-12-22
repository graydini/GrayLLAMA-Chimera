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

void server_jeveration_shutdown();
