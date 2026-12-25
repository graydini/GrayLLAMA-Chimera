#include "models.h"

#include <algorithm>
#include <cmath>
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

//
// Mistral Large 5 (Mistral's NemoChonk previews), the text path, as the lab's vLLM fork runs it
// (scripts/nemochonk/forward_spec.md):
//   - R wide residual streams: every sublayer reads a sigmoid-weighted mix of the streams and writes its output
//     into each stream with a gain, after a retention
//   - two mixers laid out by a pattern string: a gated DeltaProduct (gated delta rule, several Householder steps a
//     token) and a sparse MQA whose keys an FP8 lightning indexer picks, with an FP8 cache of K and V
//   - after a mixer, no FFN, a dense FFN, or a latent MoE whose router and routed experts read the block's input
//     streams; the activation is a tanh-clamped squared ReLU
//

//
// upstream llama.cpp's 'nemochonk' files (ggml-org 80ca635/3ea58b1, conversion/nemochonk.py): the same models under
// other names, read onto this graph. Its converter bakes what the lab computes from logits: a stream's read is
// sigmoid(read_logit), its write 2*sigmoid(write_logit), its retention the diagonal matrix
// diag(1 - max_forget*sigmoid(-retention_logit)); and it orders the delta rule's keys, values, betas and their
// convolution's channels updates before heads. The layout is in per-layer arrays (a layer with no KV head is a delta
// mixer; its FFN is dense where feed_forward_length is set, a latent MoE where expert_feed_forward_length is). The
// update count and the activation's clamp are that converter's (3 and 16). FP8 is the lab's (K, V and the indexer
// rounded) unless the GGUF says otherwise, by its keys under the arch's name (--override-kv nemochonk.fp8_kv_cache=...).
//
static void ml5_upstream_hparams(llama_model_loader & ml, llama_hparams & hparams) {
    hparams.ml5_upstream = true;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    std::string pattern;
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        const bool recr  = hparams.n_head_kv(i) == 0;
        const bool dense = hparams.n_ff(i) > 0;
        const bool moe   = hparams.n_ff_exp(i) > 0;
        if (dense && moe) {
            throw std::runtime_error(format("block %u has both a dense and an expert FFN", i));
        }
        hparams.is_recr_impl[i]  = recr;
        hparams.ml5_ffn_type[i]  = dense ? 1 : (moe ? 2 : 0);
        pattern += recr ? 'M' : '*';
        if (dense || moe) {
            pattern += dense ? '-' : 'E';
        }
    }
    if (pattern.size() >= sizeof(hparams.ml5_layer_pattern)) {
        throw std::runtime_error("the layer pattern is too long");
    }
    snprintf(hparams.ml5_layer_pattern, sizeof(hparams.ml5_layer_pattern), "%s", pattern.c_str());

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.ml5_n_wres);
    hparams.ml5_wres_max_forget = 0.0f; // baked into the retention matrix
    hparams.ml5_act_clamp       = 16.0f;
    GGML_ASSERT(hparams.ml5_n_wres > 0);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,      hparams.ml5_decay_lower_bound, false);
    hparams.ml5_n_householder = 3;
    GGML_ASSERT(hparams.ssm_n_group == hparams.ssm_dt_rank && "the gated DeltaProduct has as many key as value heads");
    GGML_ASSERT(hparams.ssm_d_inner % hparams.ssm_dt_rank == 0);
    GGML_ASSERT(hparams.ssm_d_inner / hparams.ssm_dt_rank <= hparams.ssm_d_state && "the value head is padded to the key head");

    hparams.f_norm_eps = 1e-6f;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k, false);
    // a sparse block has an indexer of its own where the file holds one (the real previews' every sparse block); one
    // without reuses the selection of the last block that has one, as the lab's shared blocks do
    // (or as the file's indexer types say, where it has them)
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 1);
    const bool typed = ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);
    bool seen = false;
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        if (hparams.is_recr(i)) {
            continue;
        }
        const std::string name = format("blk.%u.indexer.attn_k.weight", i);
        if (!typed) {
            hparams.is_indexer_full_impl[i] = ml.get_tensor_meta(name.c_str()) != nullptr;
        }
        if (hparams.indexer_top_k > 0 && !hparams.is_indexer_full(i) && !seen) {
            throw std::runtime_error("a shared indexer block must follow a full indexer block");
        }
        seen = seen || hparams.is_indexer_full(i);
    }

    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,  hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,   hparams.expert_gating_func);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,      hparams.n_expert_latent);
    std::string space;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, space);
    if (space != "score" && space != "logit") {
        throw std::runtime_error("the router's bias space is score or logit, not " + space);
    }
    hparams.ml5_bias_on_logits = space == "logit";
    GGML_ASSERT(hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);

    hparams.ml5_fp8_kv_cache = true;
    hparams.ml5_fp8_indexer  = true;
    ml.get_key(LLM_KV_ML5_FP8_KV_CACHE, hparams.ml5_fp8_kv_cache, false);
    ml.get_key(LLM_KV_ML5_FP8_INDEXER,  hparams.ml5_fp8_indexer,  false);
}

void llama_model_mistral_large5::load_arch_hparams(llama_model_loader & ml) {
    if (arch == LLM_ARCH_NEMOCHONK) {
        ml5_upstream_hparams(ml, hparams);
        type = LLM_TYPE_UNKNOWN;
        return;
    }
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    std::string pattern;
    ml.get_key(LLM_KV_ML5_LAYER_PATTERN, pattern);
    if (pattern.size() >= sizeof(hparams.ml5_layer_pattern)) {
        throw std::runtime_error("the layer pattern is too long");
    }
    snprintf(hparams.ml5_layer_pattern, sizeof(hparams.ml5_layer_pattern), "%s", pattern.c_str());

    // a block is a mixer (M or *) and the FFN symbol after it, if any (layer_pattern.py)
    std::vector<char> mixer;
    std::vector<char> ffn;
    for (size_t at = 0; at < pattern.size(); ++at) {
        const char c = pattern[at];
        if (c == 'M' || c == '*') {
            mixer.push_back(c);
            ffn.push_back(0);
        } else if ((c == '-' || c == 'E') && !ffn.empty() && ffn.back() == 0) {
            ffn.back() = c;
        } else {
            throw std::runtime_error(format("unexpected '%c' at %zu of the layer pattern", c, at));
        }
    }
    if (mixer.size() != hparams.n_layer()) {
        throw std::runtime_error(format("the layer pattern has %zu blocks, the GGUF %u", mixer.size(), hparams.n_layer()));
    }
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = mixer[i] == 'M';
        hparams.ml5_ffn_type[i] = ffn[i] == '-' ? 1 : (ffn[i] == 'E' ? 2 : 0);
        if ((hparams.n_head_kv(i) == 0) != hparams.is_recr(i)) {
            throw std::runtime_error(format("block %u: head_count_kv does not match the layer pattern", i));
        }
    }

    ml.get_key(LLM_KV_ML5_WIDE_RES_COUNT,  hparams.ml5_n_wres);
    ml.get_key(LLM_KV_ML5_WIDE_RES_FORGET, hparams.ml5_wres_max_forget);
    ml.get_key(LLM_KV_ML5_ACT_TANH_CLAMP,  hparams.ml5_act_clamp);
    GGML_ASSERT(hparams.ml5_n_wres > 0 && hparams.ml5_act_clamp > 0.0f);

    // gated DeltaProduct
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,          hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,           hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,           hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,       hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,          hparams.ssm_n_group);
    ml.get_key(LLM_KV_ML5_HOUSEHOLDER_COUNT,    hparams.ml5_n_householder);
    ml.get_key(LLM_KV_ML5_DECAY_LOWER_BOUND,    hparams.ml5_decay_lower_bound, false);
    GGML_ASSERT(hparams.ssm_n_group == hparams.ssm_dt_rank && "the gated DeltaProduct has as many key as value heads");
    GGML_ASSERT(hparams.ssm_d_inner % hparams.ssm_dt_rank == 0);
    GGML_ASSERT(hparams.ssm_d_inner / hparams.ssm_dt_rank <= hparams.ssm_d_state && "the value head is padded to the key head");
    GGML_ASSERT(hparams.ml5_n_householder >= 1);

    // sparse MQA indexer
    hparams.f_norm_eps = 1e-6f;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k, false);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 1);
    ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);
    if (hparams.indexer_top_k > 0) {
        GGML_ASSERT(hparams.indexer_n_head > 0 && hparams.indexer_head_size > 0);
        for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
            if (!hparams.is_recr(i)) {
                if (!hparams.is_indexer_full(i)) {
                    bool found = false;
                    for (uint32_t j = 0; j < i; ++j) {
                        found = found || (!hparams.is_recr(j) && hparams.is_indexer_full(j));
                    }
                    if (!found) {
                        throw std::runtime_error("a shared indexer block must follow a full indexer block");
                    }
                }
            }
        }
    }

    // latent MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,    hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,   hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,    hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,     hparams.expert_gating_func);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,   hparams.n_expert_latent);
    ml.get_key(LLM_KV_ML5_EXPERT_BIAS_LOGITS, hparams.ml5_bias_on_logits, false);
    ml.get_key(LLM_KV_ML5_FP8_KV_CACHE,       hparams.ml5_fp8_kv_cache, false);
    ml.get_key(LLM_KV_ML5_FP8_INDEXER,        hparams.ml5_fp8_indexer, false);
    GGML_ASSERT(hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_mistral_large5::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_wres    = hparams.ml5_n_wres;
    const int64_t n_hh      = hparams.ml5_n_householder;
    const int64_t key_dim   = hparams.ssm_n_group * hparams.ssm_d_state;
    const int64_t value_dim = hparams.ssm_d_inner;
    const int64_t n_v_head  = hparams.ssm_dt_rank;
    const int64_t d_conv    = hparams.ssm_d_conv;
    const int64_t conv_dim  = key_dim + n_hh * (key_dim + value_dim);
    const int64_t n_latent  = hparams.n_expert_latent;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab}, 0);
    // an upstream file's names (load_arch_hparams); its retention is a [R, R] matrix, of which the graph reads the diagonal
    const bool up = hparams.ml5_upstream;
    output_wres_read = create_tensor(tn(up ? LLM_TENSOR_HC_HEAD_READ : LLM_TENSOR_OUTPUT_WRES_READ, "weight"), {n_wres}, 0);

    if (up && hparams.n_layer_nextn > 0) {
        throw std::runtime_error("the file carries an MTP head, which this graph does not serve: one converted without it");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        if (up) {
            // upstream's converter writes a checkpoint's stray MTP tensors into the last trunk block when the model
            // declares no MTP head: held, never read
            const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP | TENSOR_SKIP_IF_VIRTUAL;
            create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, skip);
            create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, skip);
            create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, skip);
            create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, skip);
        }

        layer.attn_norm        = create_tensor(tn(LLM_TENSOR_ATTN_NORM,        "weight", i), {n_embd}, 0);
        layer.wres_attn_read   = create_tensor(tn(up ? LLM_TENSOR_HC_ATTN_READ  : LLM_TENSOR_WRES_ATTN_READ,   "weight", i), {n_wres}, 0);
        layer.wres_attn_write  = create_tensor(tn(up ? LLM_TENSOR_HC_ATTN_WRITE : LLM_TENSOR_WRES_ATTN_WRITE,  "weight", i), {n_wres}, 0);
        layer.wres_attn_retain = up ? create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX, "weight", i), {n_wres, n_wres}, 0)
                                    : create_tensor(tn(LLM_TENSOR_WRES_ATTN_RETAIN, "weight", i), {n_wres}, 0);

        if (hparams.is_recr(i)) {
            layer.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,     "weight", i), {n_embd, key_dim}, 0);
            layer.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,     "weight", i), {n_embd, n_hh * key_dim}, 0);
            layer.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,     "weight", i), {n_embd, n_hh * value_dim}, 0);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", i), {n_embd, value_dim}, 0);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", i), {n_embd, n_v_head}, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", i), {n_embd, n_v_head * n_hh}, 0);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   i), {n_v_head}, 0);
            layer.ssm_a      = up ? create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {n_v_head}, 0)
                                  : create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i),           {n_v_head}, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", i), {d_conv, conv_dim}, 0);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", i), {value_dim}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,   "weight", i), {value_dim, n_embd}, 0);
        } else {
            const int64_t n_head_kv_i = hparams.n_head_kv(i);
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_head * n_embd_head_k}, 0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_head_kv_i * n_embd_head_k}, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_head_kv_i * n_embd_head_v}, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v, n_embd}, 0);

            // the indexer's tensors are loaded whenever the GGUF has an indexer; an override of the top-k to 0 serves
            // the sparse blocks dense
            if (hparams.indexer_head_size > 0 && hparams.is_indexer_full(i)) {
                const int64_t n_idx_head = hparams.indexer_n_head;
                const int64_t n_idx_dim  = hparams.indexer_head_size;
                layer.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
                layer.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, n_idx_head * n_idx_dim}, 0);
                layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, n_idx_dim}, 0);
                layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {n_idx_dim}, 0);
                layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {n_idx_dim}, 0);
                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
            }
        }

        const uint32_t ffn_type = hparams.ml5_ffn_type[i];
        if (ffn_type == 0) {
            continue;
        }

        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);
        layer.wres_ffn_read   = create_tensor(tn(up ? LLM_TENSOR_HC_FFN_READ  : LLM_TENSOR_WRES_FFN_READ,   "weight", i), {n_wres}, 0);
        layer.wres_ffn_write  = create_tensor(tn(up ? LLM_TENSOR_HC_FFN_WRITE : LLM_TENSOR_WRES_FFN_WRITE,  "weight", i), {n_wres}, 0);
        layer.wres_ffn_retain = up ? create_tensor(tn(LLM_TENSOR_HC_FFN_MIX, "weight", i), {n_wres, n_wres}, 0)
                                   : create_tensor(tn(LLM_TENSOR_WRES_FFN_RETAIN, "weight", i), {n_wres}, 0);

        if (ffn_type == 1) {
            const int64_t n_ff_i = hparams.n_ff(i);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_i}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_i, n_embd}, 0);
            continue;
        }

        const int64_t n_ff_exp   = hparams.n_ff_exp(i);
        const int64_t n_ff_shexp = n_ff_exp * std::max<int64_t>(hparams.n_expert_shared, 1);

        layer.wres_shortcut_read = create_tensor(tn(up ? LLM_TENSOR_HC_MOE_READ      : LLM_TENSOR_WRES_SHORTCUT_READ, "weight", i), {n_wres}, 0);
        layer.ffn_shortcut_norm  = create_tensor(tn(up ? LLM_TENSOR_FFN_PRE_EXP_NORM : LLM_TENSOR_FFN_SHORTCUT_NORM,  "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp       = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,       "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b    = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,    "bias",   i), {n_expert}, 0);
        layer.ffn_routed_down    = create_tensor(tn(up ? LLM_TENSOR_FFN_LATENT_DOWN : LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, n_latent}, 0);
        layer.ffn_routed_up      = create_tensor(tn(up ? LLM_TENSOR_FFN_LATENT_UP   : LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_latent, n_embd}, 0);
        layer.ffn_routed_norm    = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,    "weight", i), {n_latent}, 0);
        layer.ffn_up_exps        = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,        "weight", i), {n_latent, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps      = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,      "weight", i), {n_ff_exp, n_latent, n_expert}, 0);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", i), {n_ff_shexp, n_embd}, 0);
    }

    // An upstream file's hyper-connection weights are read as F32 or F16 (cast to F32 where they are used), as
    // upstream reads them. Not BF16: upstream's product rounds the streams there, and rounding them to BF16 here
    // came within 5e-6 of its numbers on a tiny model, not to them.
    auto hc_type_ok = [](const ggml_tensor * t) {
        return t == nullptr || t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16;
    };
    std::vector<const ggml_tensor *> hc = { output_wres_read };
    for (const auto & layer : layers) {
        hc.insert(hc.end(), { layer.wres_attn_read, layer.wres_attn_write, layer.wres_attn_retain, layer.wres_ffn_read,
                              layer.wres_ffn_write, layer.wres_ffn_retain, layer.wres_shortcut_read });
    }
    for (const ggml_tensor * t : hc) {
        if (up && !hc_type_ok(t)) {
            throw std::runtime_error(std::string("a hyper-connection weight of type ") + ggml_type_name(t->type) +
                                     " (" + ggml_get_name(t) + "): F32 or F16 are read");
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_mistral_large5::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// read: RMSNorm(sum_r sigmoid(read_logit[r]) * streams[r]) * norm, streams [n_embd, R, n_tokens]
ggml_tensor * llama_model_mistral_large5::graph::wres_read(ggml_tensor * streams, ggml_tensor * read_logit,
                                                           ggml_tensor * norm, int il) {
    const int64_t n_wres = streams->ne[1];
    // an upstream file holds the sigmoid itself
    ggml_tensor * factor = hparams.ml5_upstream ? read_logit : ggml_sigmoid(ctx0, read_logit);
    if (hparams.ml5_upstream && read_logit->type != GGML_TYPE_F32) {
        // as wres_write: an F16 weight, cast to F32
        factor = ggml_cast(ctx0, read_logit, GGML_TYPE_F32);
    }
    ggml_tensor * mix = nullptr;
    for (int64_t r = 0; r < n_wres; ++r) {
        ggml_tensor * s = ggml_view_2d(ctx0, streams, streams->ne[0], streams->ne[2], streams->nb[2], r * streams->nb[1]);
        ggml_tensor * f = ggml_view_1d(ctx0, factor, 1, r * factor->nb[0]);
        ggml_tensor * t = ggml_mul(ctx0, s, f);
        mix = mix ? ggml_add(ctx0, mix, t) : t;
    }
    return build_norm(mix, norm, nullptr, LLM_NORM_RMS, il);
}

// write: streams[r] = streams[r] * (1 - max_forget * sigmoid(-retention[r])) + update * 2 * sigmoid(write[r])
ggml_tensor * llama_model_mistral_large5::graph::wres_write(ggml_tensor * streams, ggml_tensor * update,
                                                            ggml_tensor * write_logit, ggml_tensor * retain_logit) {
    const int64_t n_wres = streams->ne[1];
    ggml_tensor * gain;
    ggml_tensor * retain;
    if (hparams.ml5_upstream) {
        // an upstream file holds 2*sigmoid(write) and diag(retention): each stream keeps its own residual, so the
        // matrix its converter writes is diagonal, and its diagonal is the retention
        gain   = write_logit;
        retain = ggml_view_2d(ctx0, retain_logit, 1, n_wres, (n_wres + 1) * ggml_element_size(retain_logit), 0);
        // A file may hold these weights as F16 (Flash's IQ1_M holds the mix so). Upstream multiplies the F32 streams
        // by them as they are, and its CPU product of F16 weights and F32 streams is the F32 one of the weights'
        // values (the streams are not rounded): the weights cast to F32, which is exact, give its numbers.
        retain = retain_logit->type == GGML_TYPE_F32 ? ggml_cont(ctx0, retain) : ggml_cast(ctx0, retain, GGML_TYPE_F32);
        if (gain->type != GGML_TYPE_F32) {
            gain = ggml_cast(ctx0, gain, GGML_TYPE_F32);
        }
    } else {
        gain   = ggml_scale(ctx0, ggml_sigmoid(ctx0, write_logit), 2.0f);
        retain = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, ggml_scale(ctx0, retain_logit, -1.0f)),
                                 -hparams.ml5_wres_max_forget, 1.0f);
    }
    gain   = ggml_reshape_3d(ctx0, gain,   1, n_wres, 1);
    retain = ggml_reshape_3d(ctx0, retain, 1, n_wres, 1);

    ggml_tensor * upd = ggml_reshape_3d(ctx0, update, streams->ne[0], 1, streams->ne[2]);
    upd = ggml_repeat_4d(ctx0, upd, streams->ne[0], n_wres, streams->ne[2], 1);

    return ggml_add(ctx0, ggml_mul(ctx0, streams, retain), ggml_mul(ctx0, upd, gain));
}

// r(x) = relu(c * tanh(x / c))^2
ggml_tensor * llama_model_mistral_large5::graph::act(ggml_tensor * x) {
    const float c = hparams.ml5_act_clamp;
    x = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, x, 1.0f / c)), c);
    return ggml_sqr(ctx0, ggml_relu(ctx0, x));
}

//
// gated DeltaProduct: each token is n_hh steps of the gated delta rule (gdp.py, _expand_householder_updates):
// step 0 applies the token's decay, the others none; step j writes the token's j-th key, value and beta; only the
// last step reads the state with q. The value head is zero-padded to the key head so that the state is square: the
// padded rows of the state stay 0 and are dropped from the output.
//
ggml_tensor * llama_model_mistral_large5::graph::build_gdp(ggml_tensor * x, const llama_layer & layer,
                                                           llm_graph_input_rs * inp_rs, int il) {
    const auto * mctx_cur = inp_rs->mctx;

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_hh         = hparams.ml5_n_householder;
    const int64_t d_k          = hparams.ssm_d_state;
    const int64_t n_head       = hparams.ssm_dt_rank;
    const int64_t d_v          = hparams.ssm_d_inner / n_head;
    const int64_t key_dim      = n_head * d_k;
    const int64_t value_dim    = n_head * d_v;
    const int64_t conv_dim     = key_dim + n_hh * (key_dim + value_dim);
    const int64_t n_tok        = n_seq_tokens * n_seqs;

    GGML_ASSERT(ubatch.equal_seqs());

    ggml_tensor * q = build_lora_mm(layer.wq, x);
    ggml_tensor * k = build_lora_mm(layer.wk, x);
    ggml_tensor * v = build_lora_mm(layer.wv, x);
    ggml_tensor * z = build_lora_mm(layer.wqkv_gate, x);
    cb(z, "gdp_z", il);

    ggml_tensor * qkv = ggml_concat(ctx0, ggml_concat(ctx0, q, k, 0), v, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, conv_dim, n_seq_tokens, n_seqs);
    cb(qkv, "gdp_qkv", il);

    // log decay, as compute_log_decay: -exp(A_log) * softplus(decay + dt_bias), clamped below when the model says so
    ggml_tensor * g = build_lora_mm(layer.ssm_alpha, x);
    g = ggml_softplus(ctx0, ggml_add(ctx0, g, layer.ssm_dt));
    g = ggml_mul(ctx0, g, layer.ssm_a);
    if (std::isfinite(hparams.ml5_decay_lower_bound)) {
        g = ggml_clamp(ctx0, g, hparams.ml5_decay_lower_bound, INFINITY);
    }
    cb(g, "gdp_g", il);

    // betas laid out (head, step)
    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, x));
    cb(beta, "gdp_beta", il);

    // causal depthwise conv over [q | k | v], then SiLU
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_input = build_conv_state(inp_rs, conv_states_all, qkv, hparams.ssm_d_conv, conv_dim, il);
    ggml_tensor * conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, layer.ssm_conv1d));
    conv = ggml_reshape_2d(ctx0, conv, conv_dim, n_tok);
    cb(conv, "gdp_conv", il);

    const size_t es  = ggml_element_size(conv);
    const size_t row = conv->nb[1];

    // the lab's order is heads before updates ([dim, step, head]); an upstream file's is updates before heads, which
    // is already the order of the steps below ([dim, head, step])
    const bool up = hparams.ml5_upstream;
    ggml_tensor * qc = ggml_cont(ctx0, ggml_view_3d(ctx0, conv, d_k, n_head, n_tok, d_k*es, row, 0));
    ggml_tensor * kc = up
        ? ggml_cont(ctx0, ggml_view_4d(ctx0, conv, d_k, n_head, n_hh, n_tok, d_k*es, n_head*d_k*es, row, key_dim*es))
        : ggml_cont(ctx0, ggml_view_4d(ctx0, conv, d_k, n_hh, n_head, n_tok, d_k*es, n_hh*d_k*es, row, key_dim*es));
    ggml_tensor * vc = up
        ? ggml_view_4d(ctx0, conv, d_v, n_head, n_hh, n_tok, d_v*es, n_head*d_v*es, row, (key_dim + n_hh*key_dim)*es)
        : ggml_view_4d(ctx0, conv, d_v, n_hh, n_head, n_tok, d_v*es, n_hh*d_v*es, row, (key_dim + n_hh*key_dim)*es);

    // L2 norms of q and of each key, x / sqrt(sum x^2 + 1e-6) (FLA l2norm_fwd)
    qc = build_gdn_l2_norm(ctx0, qc, 1e-6f);
    kc = build_gdn_l2_norm(ctx0, kc, 1e-6f);
    cb(qc, "gdp_q", il);
    cb(kc, "gdp_k", il);

    // the steps of a token one after the other: [dim, head, step, token]
    kc = up ? kc : ggml_cont(ctx0, ggml_permute(ctx0, kc, 0, 2, 1, 3));
    vc = up ? ggml_cont(ctx0, vc) : ggml_cont(ctx0, ggml_permute(ctx0, vc, 0, 2, 1, 3));
    vc = ggml_pad(ctx0, vc, d_k - d_v, 0, 0, 0);

    ggml_tensor * qs = ggml_pad_ext(ctx0, ggml_reshape_4d(ctx0, qc, d_k, n_head, 1, n_tok), 0, 0, 0, 0, n_hh - 1, 0, 0, 0);

    ggml_tensor * gs = ggml_pad_ext(ctx0, ggml_reshape_4d(ctx0, g, 1, n_head, 1, n_tok), 0, 0, 0, 0, 0, n_hh - 1, 0, 0);
    ggml_tensor * bs = up ? ggml_reshape_3d(ctx0, beta, n_head, n_hh, n_tok)
                          : ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, beta, n_hh, n_head, n_tok), 1, 0, 2, 3));

    const int64_t n_steps = n_hh * n_seq_tokens;
    qs = ggml_reshape_4d(ctx0, qs, d_k, n_head, n_steps, n_seqs);
    kc = ggml_reshape_4d(ctx0, kc, d_k, n_head, n_steps, n_seqs);
    vc = ggml_reshape_4d(ctx0, vc, d_k, n_head, n_steps, n_seqs);
    gs = ggml_reshape_4d(ctx0, gs, 1,   n_head, n_steps, n_seqs);
    bs = ggml_reshape_4d(ctx0, bs, 1,   n_head, n_steps, n_seqs);

    ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, d_k, d_k, n_head, n_seqs);

    ggml_tensor * o = build_recurrent_attn(inp_rs, ssm_states_all, qs, kc, vc, gs, bs, state, il);

    // the last step of each token, the unpadded part of the value head: [d_v, head, token]
    o = ggml_view_3d(ctx0, o, d_v, n_head, n_tok,
            o->nb[1], o->nb[2] * n_hh, o->nb[2] * (n_hh - 1));
    o = ggml_cont(ctx0, o);
    cb(o, "gdp_o", il);

    // RMSNormGated with the gate first (norm_before_gate=False): RMSNorm_head(o * silu(z)) * w
    z = ggml_reshape_3d(ctx0, z, d_v, n_head, n_tok);
    o = ggml_rms_norm(ctx0, ggml_mul(ctx0, o, ggml_silu(ctx0, z)), hparams.f_norm_rms_eps);
    o = ggml_reshape_2d(ctx0, o, value_dim, n_tok);
    o = ggml_mul(ctx0, o, layer.ssm_norm);
    cb(o, "gdp_o_norm", il);

    return build_lora_mm(layer.wo, o);
}

//
// sparse MQA: q, k, v with no norm and no positions; K and V rounded as the FP8 cache keeps them; the indexer scores
// every cached key with its FP8 q and k and the query attends to the top-k (sparse_mqa.py, indexer.py)
//
ggml_tensor * llama_model_mistral_large5::graph::build_sparse(ggml_tensor * x, const llama_layer & layer,
                                                              llm_graph_input_attn_kv * inp_attn,
                                                              const llama_kv_cache_context * mctx_idx,
                                                              ggml_tensor ** sel_io, int il) {
    const int64_t n_embd_head_k = hparams.n_embd_head_k();
    const int64_t n_embd_head_v = hparams.n_embd_head_v();
    const int64_t n_head_kv_i   = hparams.n_head_kv(il);
    const float   kq_scale      = 1.0f / sqrtf(float(n_embd_head_k));

    ggml_tensor * q = build_lora_mm(layer.wq, x);
    ggml_tensor * k = build_lora_mm(layer.wk, x);
    ggml_tensor * v = build_lora_mm(layer.wv, x);

    // the FP8 cache: a power-of-two scale per 128 values of a token's K and of its V
    if (hparams.ml5_fp8_kv_cache) {
        cb(k, "Kcur_pre_fp8", il);
        cb(v, "Vcur_pre_fp8", il);
        k = ggml_fp8_round(ctx0, k, 128, 0.0f);
        v = ggml_fp8_round(ctx0, v, 128, 0.0f);
    }

    q = ggml_reshape_3d(ctx0, q, n_embd_head_k, n_head,      n_tokens);
    k = ggml_reshape_3d(ctx0, k, n_embd_head_k, n_head_kv_i, n_tokens);
    v = ggml_reshape_3d(ctx0, v, n_embd_head_v, n_head_kv_i, n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);

    ggml_tensor * sel = *sel_io;
    int64_t n_sel = 0;
    if (hparams.indexer_top_k > 0 && hparams.is_indexer_full(il)) {
        GGML_ASSERT(mctx_idx != nullptr);

        const int64_t n_idx_head = hparams.indexer_n_head;
        const int64_t n_idx_dim  = hparams.indexer_head_size;

        ggml_tensor * iq = build_norm(x, layer.indexer_q_norm, layer.indexer_q_norm_b, LLM_NORM, il);
        iq = build_lora_mm(layer.indexer_attn_q_b, iq);
        if (hparams.ml5_fp8_indexer) {
            cb(iq, "indexer_q_pre_fp8", il);
            iq = ggml_fp8_round(ctx0, iq, n_idx_dim, 1e-10f);
        }
        iq = ggml_reshape_3d(ctx0, iq, n_idx_dim, n_idx_head, n_tokens);
        cb(iq, "indexer_q", il);

        ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, x);
        ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
        if (hparams.ml5_fp8_indexer) {
            cb(ik, "indexer_k_pre_fp8", il);
            ik = ggml_fp8_round(ctx0, ik, n_idx_dim, 1e-10f);
        }
        ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1, n_tokens);
        cb(ik, "indexer_k", il);

        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs(), il));

        ggml_tensor * iw = build_lora_mm(layer.indexer_proj, x);
        iw = ggml_scale(ctx0, iw, 1.0f / sqrtf(float(n_idx_dim * n_idx_head)));

        // the backends' indexer kernels take 4, 16, 32 or 64 heads: pad the rest with heads of weight 0
        int64_t n_pad = 0;
        for (int64_t h : {4, 16, 32, 64}) {
            if (h >= n_idx_head) {
                n_pad = h - n_idx_head;
                break;
            }
        }
        if (n_pad > 0) {
            iq = ggml_pad(ctx0, iq, 0, n_pad, 0, 0);
            iw = ggml_pad(ctx0, iw, n_pad, 0, 0, 0);
        }
        const int64_t n_idx_head_p = n_idx_head + n_pad;

        ik = mctx_idx->get_k(ctx0, il);

        const int64_t n_stream = ik->ne[3];
        iq = ggml_view_4d(ctx0, iq, n_idx_dim, n_idx_head_p, n_tokens/n_stream, n_stream,
                iq->nb[1], iq->nb[2], iq->nb[3]/n_stream, 0);
        iw = ggml_view_4d(ctx0, iw, n_idx_head_p, n_tokens/n_stream, 1, n_stream,
                iw->nb[1], iw->nb[2]/n_stream, iw->nb[2]/n_stream, 0);

        ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;
        if (kq_mask->type != GGML_TYPE_F16) {
            kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
        }

        ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, kq_mask);
        cb(score, "indexer_score", il);

        const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
        ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
        cb(top_k, "indexer_top_k", il);

        sel = build_top_k_mask(inp_attn->self_attn_mask.raw, top_k, il);
        cb(sel, "kq_mask_dsa", il);
        *sel_io = sel;
    }

    const auto * mctx_cur = inp_attn->mctx;

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, inp_attn->get_v_idxs(), il));

    ggml_tensor * kk = mctx_cur->get_k(ctx0, il);
    ggml_tensor * vv = mctx_cur->get_v(ctx0, il);

    // the selection is made from the KQ mask, so it is split into the cache's streams as the mask is
    ggml_tensor * mask = sel;
    if (mask != nullptr) {
        GGML_ASSERT(mask->ne[3] == kk->ne[3]);
        n_sel = std::min<int64_t>(mctx_cur->get_n_kv(), hparams.indexer_top_k);
    } else {
        mask = inp_attn->self_attn_mask.raw;
    }

    ggml_tensor * out = build_attn_mha(q, kk, vv, mask, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    cb(out, "kqv_out", il);

    return build_lora_mm(layer.wo, out);
}

//
// latent MoE: the router and the routed experts read the block's input (shortcut), the shared experts the FFN's read
//
ggml_tensor * llama_model_mistral_large5::graph::build_moe(ggml_tensor * shortcut, ggml_tensor * y,
                                                           const llama_layer & layer, int il) {
    // the router in FP32 (the GGUF keeps it F32)
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, shortcut);
    cb(logits, "ffn_moe_logits", il);

    // a bias in logit space picks the experts by logits + bias, the weights stay the sigmoid of the logits
    ggml_tensor * selected = nullptr;
    if (hparams.ml5_bias_on_logits) {
        ggml_tensor * keys = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
        selected = ggml_argsort_top_k(ctx0, keys, hparams.n_expert_used());
        cb(selected, "ffn_moe_selected", il);
    }

    ggml_tensor * routed_in = build_lora_mm(layer.ffn_routed_down, shortcut);
    cb(routed_in, "ffn_routed_in", il);

    ggml_tensor * routed = build_moe_ffn(routed_in,
        nullptr,
        layer.ffn_up_exps,
        nullptr,
        layer.ffn_down_exps,
        hparams.ml5_bias_on_logits ? nullptr : layer.ffn_exp_probs_b,
        hparams.n_expert,
        hparams.n_expert_used(),
        LLM_FFN_RELU_SQR_CLAMP, hparams.expert_weights_norm,
        hparams.expert_weights_scale,
        (llama_expert_gating_func_type) hparams.expert_gating_func,
        il,
        logits,
        nullptr,
        selected);
    cb(routed, "ffn_moe_out", il);

    routed = build_norm(routed, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    routed = build_lora_mm(layer.ffn_routed_up, routed);
    cb(routed, "ffn_routed_out", il);

    ggml_tensor * shared = build_lora_mm(layer.ffn_down_shexp, act(build_lora_mm(layer.ffn_up_shexp, y)));
    cb(shared, "ffn_shexp", il);

    return ggml_add(ctx0, routed, shared);
}

llama_model_mistral_large5::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    auto * inp      = build_inp_mem_hybrid();
    auto * inp_rs   = inp->get_recr();
    auto * inp_attn = inp->get_attn();

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp_attn->mctx->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_wres = hparams.ml5_n_wres;

    // the streams start as the embedding, R times: [n_embd, R, n_tokens]
    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, n_wres, n_tokens, 1);

    ggml_tensor * sel = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint32_t ffn_type = hparams.ml5_ffn_type[il];

        ggml_tensor * x = wres_read(streams, layer.wres_attn_read, layer.attn_norm, il);
        cb(x, "attn_norm", il);

        // the routed experts read the streams as the block found them (shortcut_moe_pos1)
        ggml_tensor * shortcut = nullptr;
        if (ffn_type == 2) {
            shortcut = wres_read(streams, layer.wres_shortcut_read, layer.ffn_shortcut_norm, il);
            cb(shortcut, "shortcut_norm", il);
        }

        ggml_tensor * m = hparams.is_recr(il)
            ? build_gdp(x, layer, inp_rs, il)
            : build_sparse(x, layer, inp_attn, mctx_idx, &sel, il);
        cb(m, "mixer_out", il);

        streams = wres_write(streams, m, layer.wres_attn_write, layer.wres_attn_retain);
        cb(streams, "streams_mixer", il);

        if (ffn_type != 0) {
            ggml_tensor * y = wres_read(streams, layer.wres_ffn_read, layer.ffn_norm, il);
            cb(y, "ffn_norm", il);

            ggml_tensor * u = ffn_type == 1
                ? build_lora_mm(layer.ffn_down, act(build_lora_mm(layer.ffn_up, y)))
                : build_moe(shortcut, y, layer, il);
            cb(u, "ffn_out", il);

            streams = wres_write(streams, u, layer.wres_ffn_write, layer.wres_ffn_retain);
        }
        cb(streams, "l_out", il);
    }

    if (inp_out_ids) {
        streams = ggml_reshape_2d(ctx0, streams, n_embd * n_wres, n_tokens);
        streams = ggml_get_rows(ctx0, streams, inp_out_ids);
        streams = ggml_reshape_3d(ctx0, streams, n_embd, n_wres, streams->ne[1]);
    }

    ggml_tensor * cur = wres_read(streams, model.output_wres_read, model.output_norm, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
