// Everything of Teveration that is not the language model or the vision tower, on ggml:
// decision-token inputs, image head, CLIP text tower, 512-px decoder, dense heads. Reads the image part of Teveration-2.gguf.
// Ported from Teveration (https://github.com/DmitrofNETDev/Teveration-2), Apache-2.0.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tev {

struct ImageNet {
    // ---- constants of the checkpoint (from the GGUF metadata) -----------------------------------------------------------------
    int   n_codes = 128, code_dim = 64, codebook_size = 8192;
    int   head_width = 2048, head_depth = 8, head_heads = 16;
    int   hidden = 2560;                    // width of the backbone
    int   max_prompt_tokens = 128;
    float mask_prob = 0.6f, state_noise = 0.1f;
    std::vector<int32_t> t2i_head, t2i_tail, src_head, src_mid, src_tail;
    std::vector<std::string> i2i_tasks, i2i_instruction, i2i_decoder_text;
    std::vector<int32_t>     i2i_decoder_task;
    std::vector<std::string> dense_tasks, dense_instruction, dense_classes;
    std::vector<int32_t>     dense_channels, dense_input_hw;
    int dense_cell = 32, dense_sub = 8;
    std::vector<std::string> clip_vocab, clip_merges;

    // ---- life cycle ---------------------------------------------------------------------------------------------------------
    // use_gpu: put the weights and the graphs on the first GPU backend ggml offers (CUDA, ROCm, Metal, Vulkan ...), else CPU
    void load(const std::string & path, bool use_gpu, int n_threads);
    ~ImageNet();

    // ---- generator side -----------------------------------------------------------------------------------------------------
    // the input embeddings of the decision tokens [n_codes * hidden] for a random state [n_codes * code_dim] with k masked positions
    std::vector<float> decision_inputs(const std::vector<float> & state, int k_masked) const;
    // final hidden states of the decision tokens [n_codes * hidden] + the state -> code logits [n_codes * codebook_size]
    std::vector<float> code_logits(const std::vector<float> & hq, const std::vector<float> & state, int k_masked);
    // spatial queries of dense prediction: queries + dense_q_vis(visual tokens) -> [n * hidden]
    std::vector<float> dense_inputs(const std::vector<float> & vis, int n);
    // a task's head on the queries' final states [n * hidden] -> raw map [C, gh * sub, gw * sub] (row-major)
    std::vector<float> dense_readout(const std::string & task, const std::vector<float> & hq, int gh, int gw, int & channels);

    // ---- decoder side -------------------------------------------------------------------------------------------------------
    // CLIP token ids [77] -> per-token text features [77 * 768]
    std::vector<float> text_guidance(const std::vector<int32_t> & ids);
    // codes [n_codes] + text features (+ source image RGB in [0, 1], [3 * 512 * 512] channel-major, and its task id > 0)
    // -> image [3 * 512 * 512], channel-major, not clamped
    std::vector<float> decode(const std::vector<int32_t> & codes, const std::vector<float> & tg,
                              const std::vector<float> * source = nullptr, int task = 0);

    // a weight as float32 on the host (any stored type)
    std::vector<float> host(const std::string & name) const;
    ggml_tensor * get(const std::string & name) const;
    bool has(const std::string & name) const { return tensors.count(name) > 0; }
    std::string backend_name() const;
    ggml_backend_t gpu_backend() const { return backend; }

    // host copies of the small tables
    std::vector<float> codebook, codebook_std, mask_emb;

private:
    ggml_backend_t backend = nullptr, backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_context * ctx_data = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<float> z_in_w, z_in_b, z_pos, tc, ada, ada_f, dense_queries, dec_mask_tokens, clip_pos;
    int text_width = 768, dec_width = 1024, dec_layers = 24, dec_heads = 16, clip_layers = 12, clip_heads = 12;

    struct Graph;
    std::vector<float> run(Graph & g, ggml_tensor * out);
};

}  // namespace tev
