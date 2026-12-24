#pragma once

#include <string>

struct common_params;
struct llama_model;
struct mtmd_context;

// Native system-one three.js scene head (schema v2, prototype-memory head).
// Runs the prompt once through the shared backbone loaded by llama-server
// (embeddings, pooling none), mean-pools the token hidden rows, standardizes
// with the head's train statistics, scores the training-split scene prototypes
// by projected-hidden cosine similarity plus a learned linear domain classifier
// similarity, and returns the winning prototype's schema decoded to scene
// fields as JSON.  One path only: deterministic, no routing to another model,
// no fallback generation, no per-prompt rules; any missing file, width mismatch
// or head failure is an error.
//
// Returns empty string on error and fills err.  seconds is the wall time of
// the single backbone pass plus head forward.
std::string threejs_scene_generate(const common_params & params,
                                   llama_model * model,
                                   const std::string & model_name,
                                   const std::string & prompt,
                                   double & seconds,
                                   std::string & err);

// Vision-only path: the image goes through the vision encoder (mmproj), no text prompt.
std::string threejs_scene_generate_image(const common_params & params,
                                         llama_model * model,
                                         const std::string & model_name,
                                         mtmd_context * mctx,
                                         const std::string & marker,
                                         const std::string & image_b64,
                                         double & seconds,
                                         std::string & err);

void threejs_scene_shutdown();
