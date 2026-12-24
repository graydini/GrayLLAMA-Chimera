#pragma once

#include <string>

struct common_params;
struct llama_model;
struct mtmd_context;

// Native system-one SVG generator head (prototype memory).  Runs the prompt or
// screenshot once through the shared backbone (embeddings, pooling none),
// standardizes the hidden vector, predicts a domain distribution, projects it
// with a frozen random projection, scores the training-split SVG prototypes by
// projected-hidden cosine similarity plus domain similarity, and returns the
// winning prototype's SVG markup.  One path only: deterministic, no fallback
// generation.
std::string svg_generator_generate(const common_params & params,
                                   llama_model * model,
                                   const std::string & model_name,
                                   const std::string & prompt,
                                   double & seconds,
                                   std::string & err);

// Vision-only path: the image goes through the vision encoder (mmproj), no text prompt.
std::string svg_generator_generate_image(const common_params & params,
                                         llama_model * model,
                                         const std::string & model_name,
                                         mtmd_context * mctx,
                                         const std::string & marker,
                                         const std::string & image_b64,
                                         double & seconds,
                                         std::string & err);

void svg_generator_shutdown();
