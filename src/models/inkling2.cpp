#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    nf_table = create_tensor(tn(LLM_TENSOR_NF_TABLE), {1347}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);

    // a matrix of 3 to 5-bit codes if the file has it, or else an ordinary one
    auto create_nf = [&](const LLM_TN_IMPL & weight, const LLM_TN_IMPL & codes, int64_t n_cols, int64_t n_rows) {
        if (!nf_table) {
            return create_tensor(weight, {n_cols, n_rows}, 0);
        }
        const ggml_tensor * meta = ml->get_tensor_meta(codes.str().c_str());
        if (!meta || meta->ne[1] < 1 || n_rows % 32 != 0 || (n_cols != 2304 && n_cols != 3072)) {
            throw std::runtime_error(format("inkling2: missing or invalid tensor '%s'", codes.str().c_str()));
        }
        const int64_t group = n_cols/meta->ne[1];
        const int64_t bits  = (meta->ne[0] - 16)/group;
        if (bits < 3 || bits > 5 || group != (bits == 5 ? 64 : 128)) {
            throw std::runtime_error(format("inkling2: unsupported code size in tensor '%s'", codes.str().c_str()));
        }
        return create_tensor(codes, {16 + group*bits, n_cols/group, n_rows/32}, 0);
    };

    if (nf_table) {
        const ggml_tensor * q4   = ml->get_tensor_meta(tn(LLM_TENSOR_OUTPUT, "nf_q4").str().c_str());
        const ggml_tensor * q3   = ml->get_tensor_meta(tn(LLM_TENSOR_OUTPUT, "nf_q3").str().c_str());
        const ggml_tensor * tail = ml->get_tensor_meta(tn(LLM_TENSOR_OUTPUT, "nf_tail").str().c_str());
        const ggml_tensor * rows = ml->get_tensor_meta(tn(LLM_TENSOR_OUTPUT, "nf_tail_scale").str().c_str());
        if (!q4 || !q3 || !tail || !rows || 32*(q4->ne[2] + q3->ne[2]) + rows->ne[0] >= n_vocab_padded) {
            throw std::runtime_error("inkling2: missing or invalid parts of the output table");
        }
        output = create_nf(tn(LLM_TENSOR_OUTPUT, "weight"), tn(LLM_TENSOR_OUTPUT, "nf_q4"), n_embd, 32*q4->ne[2]);
        nf_mats[output] = {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_rot_sign"), {n_embd}, 0),
            create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_rot_q"),    {9, 9}, 0),
            nullptr, nullptr,
        };
        nf_output.q3            = create_nf(tn(LLM_TENSOR_OUTPUT, "weight"), tn(LLM_TENSOR_OUTPUT, "nf_q3"), n_embd, 32*q3->ne[2]);
        nf_output.tail          = create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_tail"),          {tail->ne[0]}, 0);
        nf_output.tail_index    = create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_tail_index"),    {2}, 0);
        nf_output.tail_scale    = create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_tail_scale"),    {rows->ne[0]}, 0);
        nf_output.tail_codebook = create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_tail_codebook"), {1024}, 0);
        nf_output.rest          = create_tensor(tn(LLM_TENSOR_OUTPUT, "rest"), {n_embd, n_vocab_padded - 32*(q4->ne[2] + q3->ne[2]) - rows->ne[0]}, 0);
        nf_output.pos           = create_tensor(tn(LLM_TENSOR_OUTPUT, "nf_pos"), {n_vocab_padded}, 0);
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab_padded}, 0);
        prec_policy.set_acc(output, GGML_PREC_F32);
    }
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    // trellis-coded experts, see ggml_mul_mat_id_tb
    ggml_tensor * tb_codebook = create_tensor(tn(LLM_TENSOR_TRELLIS_CODEBOOK), {1024}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);

    auto create_tb_exps = [&](llm_tensor tensor, int il, int64_t n_cols, int64_t n_rows) {
        const ggml_tensor * meta = ml->get_tensor_meta(tn(tensor, "tb_data", il).str().c_str());
        if (!meta || n_cols % 576 != 0) {
            throw std::runtime_error(format("inkling2: missing or invalid trellis-coded experts in layer %d", il));
        }
        ggml_tensor * data = create_tensor(tn(tensor, "tb_data", il), {meta->ne[0]}, 0);
        llama_tb_exps tb;
        tb.index    = create_tensor(tn(tensor, "tb_index",    il), {2, n_expert}, 0);
        tb.scale    = create_tensor(tn(tensor, "tb_scale",    il), {n_rows, n_expert}, 0);
        tb.rot_sign = create_tensor(tn(tensor, "tb_rot_sign", il), {n_cols}, 0);
        tb.rot_q    = create_tensor(tn(tensor, "tb_rot_q",    il), {9, 9}, 0);
        tb.codebook = tb_codebook;
        tb_exps[data] = tb;
        return data;
    };

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        auto create_attn = [&](llm_tensor tensor, int64_t n_cols, int64_t n_rows) {
            return create_nf(tn(tensor, "weight", i), tn(tensor, "nf_data", i), n_cols, n_rows);
        };
        layer.wq        = create_attn(LLM_TENSOR_ATTN_Q,    n_embd, n_embd_head*n_head);
        layer.wk        = create_attn(LLM_TENSOR_ATTN_K,    n_embd, n_embd_head*n_head_kv);
        layer.wv        = create_attn(LLM_TENSOR_ATTN_V,    n_embd, n_embd_head*n_head_kv);
        layer.wo        = create_attn(LLM_TENSOR_ATTN_OUT,  n_embd_head*n_head, n_embd);
        layer.wqkv_gate = create_attn(LLM_TENSOR_ATTN_GATE, n_embd, n_embd_head*n_head);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_attn(LLM_TENSOR_ATTN_REL, n_embd, n_rel*n_head);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        if (nf_table) {
            // all but the attention output have the same input rotation
            nf_mat in;
            in.rot_sign = create_tensor(tn(LLM_TENSOR_ATTN_Q, "nf_rot_sign", i), {n_embd}, 0);
            in.rot_q    = create_tensor(tn(LLM_TENSOR_ATTN_Q, "nf_rot_q",    i), {9, 9}, 0);
            for (ggml_tensor * w : { layer.wq, layer.wk, layer.wv, layer.wqkv_gate, layer.attn_rel }) {
                nf_mats[w] = in;
            }
            nf_mat & out = nf_mats[layer.wo];
            out.rot_sign = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "nf_rot_sign", i), {n_embd_head*n_head}, 0);
            out.rot_q    = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "nf_rot_q",    i), {3, 3}, 0);

            for (llm_tensor tensor : { LLM_TENSOR_ATTN_Q, LLM_TENSOR_ATTN_OUT }) {
                const ggml_tensor * meta = ml->get_tensor_meta(tn(tensor, "corr_b", i).str().c_str());
                if (meta) {
                    nf_mat & mat = nf_mats[tensor == LLM_TENSOR_ATTN_Q ? layer.wq : layer.wo];
                    const int64_t n_cols = tensor == LLM_TENSOR_ATTN_Q ? n_embd : n_embd_head*n_head;
                    const int64_t n_rows = tensor == LLM_TENSOR_ATTN_Q ? n_embd_head*n_head : n_embd;
                    mat.corr_a = create_tensor(tn(tensor, "corr_a", i), {meta->ne[1], n_rows}, 0);
                    mat.corr_b = create_tensor(tn(tensor, "corr_b", i), {n_cols, meta->ne[1]}, 0);
                }
            }
        }

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        if (tb_codebook) {
            layer.ffn_gate_up_exps = create_tb_exps(LLM_TENSOR_FFN_GATE_UP_EXPS, i, n_embd, 2*n_ff_exp);
            layer.ffn_down_exps    = create_tb_exps(LLM_TENSOR_FFN_DOWN_EXPS,    i, n_ff_exp, n_embd);
            continue;
        }
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

llama_model::memory_layers llama_model_inkling2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// an internal op of inkling2 with a CPU and a Vulkan implementation, see ggml-cpu/ops.cpp
static ggml_tensor * inkling2_op(ggml_context * ctx, const char * id, std::vector<ggml_tensor *> args, int64_t ne0, int64_t ne1, int64_t ne2, float f0 = 0.0f, ggml_type type = GGML_TYPE_F32, float f1 = 0.0f) {
    ggml_tensor * res = ggml_custom_4d(ctx, type, ne0, ne1, ne2, 1, args.data(), args.size(), nullptr, GGML_N_TASKS_MAX, const_cast<char *>(id));
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS],     &f0, sizeof(f0));
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 1], &f1, sizeof(f1));
    return res;
}

// multiply with scale, scale each row down to an L2 norm of at most threshold, multiply with the factor of the token, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * factor) {
    std::vector<ggml_tensor *> args = { cur };
    if (scale) {
        args.push_back(scale);
    }
    if (factor) {
        args.push_back(factor);
    }
    return inkling2_op(ctx0, "ggml_inkling2_clip", args, cur->ne[0], cur->ne[1], cur->ne[2], threshold, GGML_TYPE_F32, (scale ? 1 : 0) + (factor ? 2 : 0));
}

// attention over the depth: mix the earlier block outputs and cur with learned queries, optionally followed by an rms_norm for one query
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, ggml_tensor * norm) {
    GGML_ASSERT(blocks.size() + 1 <= 8 && query->ne[1] <= 4);

    std::vector<ggml_tensor *> args = { query };
    for (ggml_tensor * block : blocks) {
        args.push_back(ggml_reshape_2d(ctx0, block, n_embd, n_tokens));
    }
    args.push_back(ggml_reshape_2d(ctx0, cur, n_embd, n_tokens));

    // a custom op has less than GGML_MAX_SRC sources
    const bool with_norm = norm && args.size() + 1 < GGML_MAX_SRC;
    if (with_norm) {
        GGML_ASSERT(query->ne[1] == 1);
        args.push_back(norm);
    }

    ggml_tensor * res = inkling2_op(ctx0, "ggml_inkling2_mix", args, n_embd, n_tokens, query->ne[1], 1e-6f, GGML_TYPE_F32, with_norm ? hparams.f_norm_rms_eps : 0.0f); // [n_embd, n_tokens, n_queries]
    return norm && !with_norm ? build_norm(res, norm, nullptr, LLM_NORM_RMS, -1) : res;
}

// multiply with a matrix of 3 to 5-bit codes, or an ordinary one
ggml_tensor * llama_model_inkling2::graph::mm(ggml_tensor * w, ggml_tensor * x) {
    const auto & m  = static_cast<const llama_model_inkling2 &>(model);
    const auto   it = m.nf_mats.find(w);
    if (it == m.nf_mats.end()) {
        return build_lora_mm(w, x);
    }
    const nf_mat & mat = it->second;
    const int64_t  n   = x->ne[0];

    ggml_tensor *& y = rotated[{x, mat.rot_sign}];
    if (!y) {
        y = inkling2_op(ctx0, "ggml_inkling2_rot", { x, mat.rot_sign, mat.rot_q }, n/128 + n/4, x->ne[1], 1, 0.0f, GGML_TYPE_I32);
    }
    ggml_tensor * res = inkling2_op(ctx0, "ggml_inkling2_nf", { w, m.nf_table, y }, w->ne[2]*32, x->ne[1], 1);
    if (mat.corr_a) {
        res = ggml_add(ctx0, ggml_mul_mat(ctx0, mat.corr_a, ggml_mul_mat(ctx0, mat.corr_b, x)), res);
    }
    return res;
}

ggml_tensor * llama_model_inkling2::graph::build_nf_output(ggml_tensor * cur) {
    const auto & m   = static_cast<const llama_model_inkling2 &>(model);
    const auto & out = m.nf_output;
    const auto & mat = m.nf_mats.at(model.output);
    const int64_t n  = cur->ne[1];

    ggml_tensor * q4 = mm(model.output, cur);
    ggml_tensor * q3 = inkling2_op(ctx0, "ggml_inkling2_nf", { out.q3, m.nf_table, rotated.at({cur, mat.rot_sign}) }, out.q3->ne[2]*32, n, 1);

    // the trellis-coded rows are like a single expert that all tokens use
    ggml_tensor * ids  = ggml_cast(ctx0, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n), 0.0f), GGML_TYPE_I32);
    ggml_tensor * tail = ggml_mul_mat_id_tb(ctx0, out.tail, out.tail_index, out.tail_scale, out.tail_codebook, mat.rot_sign, mat.rot_q,
            ggml_reshape_3d(ctx0, cur, n_embd, 1, n), ids);

    ggml_tensor * rest = ggml_mul_mat(ctx0, out.rest, cur);

    return inkling2_op(ctx0, "ggml_inkling2_unsort", { out.pos, q4, q3, ggml_reshape_2d(ctx0, tail, tail->ne[0], n), rest }, out.pos->ne[0], n, 1);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        ggml_tensor * residual) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    if (!dynamic && n_seqs == 1) {
        const auto * mctx_cur = recr->mctx;
        const size_t row_size  = state->nb[1];
        const size_t cell_offs = mctx_cur->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state);
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, n_seqs, row_size, cell_offs);
        std::vector<ggml_tensor *> args = { ggml_reshape_2d(ctx0, cur, n_channels, n_tokens), ggml_is_contiguous(past) ? past : ggml_cont(ctx0, past), weight };
        args.push_back(residual);
        args.push_back(cell);
        ggml_tensor * out = inkling2_op(ctx0, "ggml_inkling2_conv", args, n_channels, n_tokens, 1, 1.0f/sqrtf(n_conv + 1), GGML_TYPE_F32, 1.0f);
        ggml_build_forward_expand(gf, out);
        return out;
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    if (residual) {
        out = ggml_add(ctx0, residual, out);
    }
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - tanh(forget))*cur + tanh(gain)*message, both computed from cur and message.
// Then the norm of the layer input
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl, ggml_tensor * norm, int il) {
    if (loop.ctrl_down[ctrl]->type == GGML_TYPE_Q8_0 && loop.ctrl_gain[ctrl]->type == GGML_TYPE_Q8_0 && loop.ctrl_forget[ctrl]->type == GGML_TYPE_Q8_0 && loras->empty()) {
        ggml_tensor * a = inkling2_op(ctx0, "ggml_inkling2_ctrl_down", { cur, message, loop.ctrl_down[ctrl] }, loop.ctrl_down[ctrl]->ne[1], n_tokens, 1, 1e-6f);
        return inkling2_op(ctx0, "ggml_inkling2_ctrl_gate", { cur, message, a, loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl], norm }, n_embd, n_tokens, 1, hparams.f_norm_rms_eps);
    }

    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = build_lora_mm(loop.ctrl_gain[ctrl],   gate);
    ggml_tensor * forget = build_lora_mm(loop.ctrl_forget[ctrl], gate);

    cur = inkling2_op(ctx0, "ggml_inkling2_gate", { cur, message, gain, forget }, n_embd, n_tokens, 1);
    return build_norm(cur, norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[1], ctrl*messages->nb[2]);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    const bool new_block = ip % hparams.attn_res_block_size == 0;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query && is_swa && !messages) {
        inputs[0] = inputs[1] = inputs[2] = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.attn_res_query, layer.attn_norm), n_embd, n_tokens);
    } else if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], (is_swa ? 0 : j)*mixed->nb[2]);
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        ggml_tensor * norms[3] = {layer.attn_q_inp_norm, layer.attn_k_inp_norm, layer.attn_v_inp_norm};
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j, is_swa ? layer.attn_norm : norms[j], il);
        }
    } else if (is_swa && layer.attn_res_query) {
        // has the norm
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur  = mm(layer.wq,        inputs[0]);
        ggml_tensor * Kcur  = mm(layer.wk,        inputs[1]);
        ggml_tensor * Vcur  = mm(layer.wv,        inputs[2]);
        ggml_tensor * Rcur;
        bool r_split = false;
        if (n_tokens == 1) {
            const auto & m  = static_cast<const llama_model_inkling2 &>(model);
            const auto   it = m.nf_mats.find(layer.attn_rel);
            if (it != m.nf_mats.end() && hparams.n_relative == 16 && n_head == 24) {
                const nf_mat & mat = it->second;
                ggml_tensor *& y = rotated[{inputs[0], mat.rot_sign}];
                if (!y) {
                    y = inkling2_op(ctx0, "ggml_inkling2_rot", { inputs[0], mat.rot_sign, mat.rot_q },
                            inputs[0]->ne[0]/128 + inputs[0]->ne[0]/4, inputs[0]->ne[1], 1, 0.0f, GGML_TYPE_I32);
                }
                Rcur = inkling2_op(ctx0, "ggml_inkling2_nf_split", { layer.attn_rel, m.nf_table, y },
                        hparams.n_relative, n_head, 3);
                r_split = true;
            } else {
                Rcur = mm(layer.attn_rel, inputs[0]);
            }
        } else {
            Rcur = mm(layer.attn_rel, inputs[0]);
        }
        ggml_tensor * gate  = mm(layer.wqkv_gate, inputs[0]);
        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

        // add these step by step, so that the matrices are next to each other and backends can run them at the same time
        if (messages) {
            for (ggml_tensor * input : inputs) {
                if (input->op == GGML_OP_CUSTOM) {
                    ggml_build_forward_expand(gf, input->src[2]);
                }
            }
        }
        for (ggml_tensor * input : inputs) {
            ggml_build_forward_expand(gf, input);
        }
        for (ggml_tensor * input : inputs) {
            for (const auto & [key, y] : rotated) {
                if (key.first == input) {
                    ggml_build_forward_expand(gf, y);
                }
            }
        }
        for (ggml_tensor * res : { Kcur, Vcur, Rcur, gate, sinks, Qcur }) {
            ggml_build_forward_expand(gf, res);
        }

        Kcur = convolve(Kcur, layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0, nullptr);
        Vcur = convolve(Vcur, layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);

        ggml_tensor * Qraw = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
        ggml_tensor * Kraw = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        if (n_tokens == 1) {
            std::vector<ggml_tensor *> qk_args = { Qraw, Kraw, layer.attn_q_clip };
            if (!is_swa) {
                qk_args.push_back(tau);
            }
            ggml_tensor * qk = inkling2_op(ctx0, "ggml_inkling2_clip_qk", qk_args,
                    n_embd_head, n_head + n_head_kv, 1, hparams.f_qk_clip, GGML_TYPE_F32,
                    is_swa ? 0.0f : 1.0f);
            Qcur = ggml_view_3d(ctx0, qk, n_embd_head, n_head, 1, qk->nb[1], qk->nb[2], 0);
            Kcur = ggml_view_3d(ctx0, qk, n_embd_head, n_head_kv, 1, qk->nb[1], qk->nb[2],
                    (size_t) n_embd_head*n_head*sizeof(float));
        } else {
            Qcur = clip(Qraw, layer.attn_q_clip, hparams.f_qk_clip, is_swa ? nullptr : tau);
            Kcur = clip(Kraw, nullptr, hparams.f_qk_clip);
        }
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        if (!r_split) {
            Rcur = ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens);
        }
        std::vector<ggml_tensor *> bias_args = { layer.attn_rel_bias, Rcur, sinks, layer.attn_rel_clip };
        if (!is_swa) {
            bias_args.push_back(tau);
        }
        ggml_tensor * bias = inkling2_op(ctx0, "ggml_inkling2_bias", bias_args, layer.attn_rel_bias->ne[1] + 1, n_head, n_tokens,
                hparams.f_relative_clip, GGML_TYPE_F32, is_swa ? 0.0f : 1.0f);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, bias, sinks, 1.0f/sqrtf(n_embd_head), il);

        cur = inkling2_op(ctx0, "ggml_inkling2_sigmul", { cur, gate }, cur->ne[0], cur->ne[1], cur->ne[2], 0.0f, GGML_TYPE_F32, 0.0f);
        cur = convolve(mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa, new_block ? nullptr : inpSA);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (new_block) {
        blocks.push_back(inpSA);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query, messages ? nullptr : layer.ffn_norm), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN, layer.ffn_norm, il);
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd, ffn_inp);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = static_cast<const llama_model_inkling2 &>(model).nf_table ? build_nf_output(cur) : build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
