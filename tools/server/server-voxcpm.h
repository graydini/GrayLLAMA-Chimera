#pragma once

struct common_params;

// VoxCPM voice engine, served from inside llama-server.
//
// When --voxcpm-model is set, llama-server does not load a llama model at all:
// it serves the VoxCPM2 speech model on the same host/port, with the OpenAI
// speech surface (/v1/audio/speech), the voice catalog (/v1/voices) and the
// existing prompt-feature store, all in this binary and on this repository's
// ggml.
bool server_voxcpm_enabled(const common_params & params);

int server_voxcpm_run(common_params & params);
