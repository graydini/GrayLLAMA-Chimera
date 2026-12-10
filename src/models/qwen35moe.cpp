#include "models.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

namespace {

// LoopCD-Hidden extrapolation strength (arXiv:2610.02185). The reference wrapper
// defaults to 0.15 at three passes; 0 disables the extrapolation.
float qwen35moe_loop_cd_from_env() {
    const char * v = getenv("LLAMA_MOE_LOOP_CD");

    return v ? (float) atof(v) : 0.15f;
}

} // namespace

void llama_model_qwen35moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // Optional looped depth, after jasontitus/loopedqwen: the trunk is split into
    // prelude [0, start), core [start, end) executed `passes` times and coda
    // [end, n_layer). The window comes from --loop-* or the LOOP env knobs; the
    // revisits share the physical block caches, so no slot is multiplied.
    {
        const int nl = (int) hparams.n_layer();
        int start  = -1;
        int end    = -1;
        int passes = 1;

        if (const char * v = getenv("LLAMA_MOE_LOOP_START"))  start  = atoi(v);
        if (const char * v = getenv("LLAMA_MOE_LOOP_END"))    end    = atoi(v);
        if (const char * v = getenv("LLAMA_MOE_LOOP_PASSES")) passes = atoi(v);

        if (passes <= 1 && params.loop_count > 1) {
            start  = params.loop_start;
            end    = params.loop_end;
            passes = params.loop_count;
        }
        if (passes > 1 && start >= 0 && end > start && end <= nl) {
            hparams.loop_start = (uint32_t) start;
            hparams.loop_end   = (uint32_t) end;
            hparams.loop_count = (uint32_t) passes;
            LLAMA_LOG_INFO("%s: looping process: layers [%d, %d) x %d passes, loopcd omega = %.3f\n",
                    __func__, start, end, passes, qwen35moe_loop_cd_from_env());
        } else if (passes > 1) {
            LLAMA_LOG_WARN("%s: ignoring loop window [%d, %d) x %d passes for %d layers\n",
                    __func__, start, end, passes, nl);
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_122B_A10B; break;
        case 60: type = LLM_TYPE_397B_A17B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);

    // Optional looped-qwen adapter: the trained gated workspace lives in the same
    // GGUF under blk.<bid>.loop.* (see examples/looped-qwen/). Missing -> the passes
    // are plain layer re-execution, which is what the reference does at step 0.
    if (hparams.loop_count > 1) {
        const int     ls   = (int) hparams.loop_start;
        const int     le   = (int) hparams.loop_end;
        const int64_t lrk  = 128;
        const int     ntb  = 7;

        loop_entry_a      = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "entry_a",      ls), {2*n_embd, lrk}, TENSOR_NOT_REQUIRED);
        loop_entry_b      = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "entry_b",      ls), {lrk, n_embd},     TENSOR_NOT_REQUIRED);
        loop_entry_norm_s = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "entry_norm_s", ls), {n_embd},           TENSOR_NOT_REQUIRED);
        loop_entry_norm_a = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "entry_norm_a", ls), {n_embd},           TENSOR_NOT_REQUIRED);
        loop_g_state      = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_state",      ls), {n_embd},           TENSOR_NOT_REQUIRED);
        loop_g_state_pass = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_state_pass", ls), {n_embd, ntb},      TENSOR_NOT_REQUIRED);
        loop_g_state_rem  = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_state_rem",  ls), {n_embd, ntb},      TENSOR_NOT_REQUIRED);
        loop_g_mix        = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_mix",        ls), {n_embd},           TENSOR_NOT_REQUIRED);
        loop_g_mix_pass   = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_mix_pass",   ls), {n_embd, ntb},      TENSOR_NOT_REQUIRED);
        loop_g_mix_rem    = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "g_mix_rem",    ls), {n_embd, ntb},      TENSOR_NOT_REQUIRED);

        const bool have_entry = loop_entry_a && loop_entry_b && loop_entry_norm_s && loop_entry_norm_a &&
                loop_g_state && loop_g_state_pass && loop_g_state_rem && loop_g_mix && loop_g_mix_pass && loop_g_mix_rem;

        if (have_entry) {
            loop_mixers.resize((size_t) (le - ls));
            for (int i = 0; i < le - ls; ++i) {
                const int bid = ls + i;
                auto & mx = loop_mixers[i];
                mx.norm        = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_norm",        bid), {n_embd},      TENSOR_NOT_REQUIRED);
                mx.a           = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_a",           bid), {n_embd, lrk},  TENSOR_NOT_REQUIRED);
                mx.b           = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_b",           bid), {lrk, n_embd},  TENSOR_NOT_REQUIRED);
                mx.gamma       = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_gamma",       bid), {n_embd},      TENSOR_NOT_REQUIRED);
                mx.gamma_pass  = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_gamma_pass",  bid), {n_embd, ntb}, TENSOR_NOT_REQUIRED);
                mx.gamma_rem   = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_gamma_rem",   bid), {n_embd, ntb}, TENSOR_NOT_REQUIRED);
                mx.dkappa      = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_dkappa",      bid), {n_embd},      TENSOR_NOT_REQUIRED);
                mx.dkappa_pass = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_dkappa_pass", bid), {n_embd, ntb}, TENSOR_NOT_REQUIRED);
                mx.dkappa_rem  = create_tensor(tn(LLM_TENSOR_LOOP_WEIGHT, "mix_dkappa_rem",  bid), {n_embd, ntb}, TENSOR_NOT_REQUIRED);
                if (!mx.norm || !mx.a || !mx.b || !mx.gamma || !mx.gamma_pass || !mx.gamma_rem ||
                        !mx.dkappa || !mx.dkappa_pass || !mx.dkappa_rem) {
                    LLAMA_LOG_WARN("%s: loop mixer %d incomplete, dropping the cross-pass mixers\n", __func__, i);
                    loop_mixers.clear();
                    break;
                }
            }
        }
        LLAMA_LOG_INFO("%s: loop window [%d, %d) x %d passes, loopcd omega = %.3f, workspace entry %s, %d mixers\n",
                __func__, ls, le, (int) hparams.loop_count, qwen35moe_loop_cd_from_env(),
                have_entry ? "present" : "absent", (int) loop_mixers.size());
    }
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // MTP block looks like a full-attention Qwen3.5 decoder block with MoE FFN.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, mtp_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, mtp_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, mtp_flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, mtp_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35moe::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35moe::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    const bool ldbg = getenv("LLAMA_MOE_LOOP_DEBUG") != nullptr;
    if (ldbg) {
        LLAMA_LOG_INFO("LOOPDBG prologue: n_tokens %lld n_seqs %lld ubatch_tokens %lld loop=[%d,%d)x%d\n",
                (long long) n_tokens, (long long) ubatch.n_seqs, (long long) ubatch.n_tokens,
                (int) hparams.loop_start, (int) hparams.loop_end, (int) hparams.loop_count);
    }

    inpL = build_inp_embd(model.tok_embd);
    if (ldbg) {
        LLAMA_LOG_INFO("LOOPDBG post-embd ne=[%lld %lld %lld %lld]\n",
                (long long) inpL->ne[0], (long long) inpL->ne[1], (long long) inpL->ne[2], (long long) inpL->ne[3]);
    }

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();
    if (ldbg) {
        LLAMA_LOG_INFO("LOOPDBG post-mem-hybrid\n");
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    if (ldbg) {
        LLAMA_LOG_INFO("LOOPDBG post-pos/outids\n");
    }

    // ---- looped-qwen recurrent depth (jasontitus/loopedqwen gated workspace) ----
    // prelude runs once, the core window runs `loop_passes` times and re-enters from
    // the prelude anchor through the trained workspace entry, every core block is
    // conditioned on the previous pass by its cross-pass mixer, and the final pass is
    // extrapolated along the loop direction (LoopCD-Hidden, arXiv:2610.02185).
    const llama_model_qwen35moe & m35 = (const llama_model_qwen35moe &) model;

    const int  loop_start  = (int) hparams.loop_start;
    const int  loop_end    = (int) hparams.loop_end;
    const int  loop_passes = hparams.loop_count > 1 ? (int) hparams.loop_count : 1;
    const bool loop_on     = loop_passes > 1 && loop_start >= 0 && loop_end > loop_start && loop_end <= n_layer;
    const int  loop_width  = loop_on ? loop_end - loop_start : 0;

    const float loop_cd = loop_on ? qwen35moe_loop_cd_from_env() : 0.0f;

    std::vector<int>  plan_il;
    std::vector<int>  plan_pass;
    std::vector<bool> plan_last;

    if (loop_on) {
        for (int i = 0; i < loop_start; ++i) {
            plan_il.push_back(i);
            plan_pass.push_back(-1);
        }
        for (int p = 0; p < loop_passes; ++p) {
            for (int j = loop_start; j < loop_end; ++j) {
                plan_il.push_back(j);
                plan_pass.push_back(p);
            }
        }
        for (int i = loop_end; i < n_layer; ++i) {
            plan_il.push_back(i);
            plan_pass.push_back(-1);
        }
    } else {
        for (int i = 0; i < n_layer; ++i) {
            plan_il.push_back(i);
            plan_pass.push_back(-1);
        }
    }
    plan_last.resize(plan_il.size());
    for (size_t s = 0; s < plan_il.size(); ++s) {
        plan_last[s] = plan_pass[s] < 0 || s + 1 == plan_il.size() || plan_pass[s + 1] != plan_pass[s];
    }

    static const bool loop_dbg = getenv("LLAMA_MOE_LOOP_DEBUG") != nullptr;
    auto mul2 = [&](const char * tag, ggml_tensor * a, ggml_tensor * b) {
        if (loop_dbg) {
            LLAMA_LOG_INFO("LOOPDBG %s a=[%lld %lld %lld %lld] b=[%lld %lld %lld %lld]\n", tag,
                    (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
                    (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3]);
        }
        return ggml_mul(ctx0, a, b);
    };

    // per-token RMS of a [n_embd, n_tokens] stream -> [1, n_tokens]
    auto rms_tok = [&](ggml_tensor * x) {
        ggml_tensor * s = ggml_sqr(ctx0, x);
        s = ggml_sum_rows(ctx0, s);
        s = ggml_scale(ctx0, s, 1.0f/(float) n_embd);

        return ggml_sqrt(ctx0, s);
    };

    // base + pass[p_idx] + rem[r_idx] of a [n_embd, 8] conditioning table -> [n_embd, 1]
    auto gate_row = [&](ggml_tensor * base, ggml_tensor * pass, ggml_tensor * rem, int p_idx, int r_idx) {
        ggml_tensor * g = ggml_reshape_2d(ctx0, base, n_embd, 1);
        if (pass) {
            g = ggml_add(ctx0, g, ggml_view_2d(ctx0, pass, n_embd, 1, pass->nb[1], (size_t) p_idx * pass->nb[1]));
        }
        if (rem) {
            g = ggml_add(ctx0, g, ggml_view_2d(ctx0, rem, n_embd, 1, rem->nb[1], (size_t) r_idx * rem->nb[1]));
        }

        return g;
    };

    auto build_entry = [&](ggml_tensor * s_prev, ggml_tensor * anchor, int p_idx, int r_idx) {
        ggml_tensor * ns  = build_norm(s_prev, m35.loop_entry_norm_s, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * na  = build_norm(anchor, m35.loop_entry_norm_a, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * sh  = mul2("entry_sh", ns, rms_tok(anchor));   // anchor-scaled per token
        ggml_tensor * cat = ggml_concat(ctx0, ns, na, 0);
        ggml_tensor * d   = build_lora_mm(m35.loop_entry_b, build_lora_mm(m35.loop_entry_a, cat));
        ggml_tensor * gs  = ggml_tanh(ctx0, gate_row(m35.loop_g_state, m35.loop_g_state_pass, m35.loop_g_state_rem, p_idx, r_idx));
        ggml_tensor * gm  = gate_row(m35.loop_g_mix, m35.loop_g_mix_pass, m35.loop_g_mix_rem, p_idx, r_idx);
        ggml_tensor * out = ggml_add(ctx0, anchor, mul2("entry_gs", ggml_sub(ctx0, sh, anchor), gs));

        cb(out, "loop_entry_base", -1);
        cb(d,   "loop_entry_delta", -1);

        return ggml_add(ctx0, out, mul2("entry_gm", d, gm));
    };

    auto build_mixer = [&](ggml_tensor * x, ggml_tensor * m_prev, int mi, int p_idx, int r_idx) {
        const auto & mx = m35.loop_mixers[mi];

        ggml_tensor * u  = build_norm(m_prev, mx.norm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * d  = build_lora_mm(mx.b, build_lora_mm(mx.a, u));
        ggml_tensor * gk = gate_row(mx.dkappa, mx.dkappa_pass, mx.dkappa_rem, p_idx, r_idx);
        ggml_tensor * gm = gate_row(mx.gamma,  mx.gamma_pass,  mx.gamma_rem,  p_idx, r_idx);

        return ggml_add(ctx0, ggml_add(ctx0, x, mul2("mix_gk", x, gk)), mul2("mix_gm", d, gm));
    };

    std::vector<ggml_tensor *> pass_in_cur (loop_width, nullptr);
    std::vector<ggml_tensor *> pass_in_prev(loop_width, nullptr);
    ggml_tensor * loop_anchor = nullptr;
    ggml_tensor * pass_out    = nullptr;

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (size_t plan_step = 0; plan_step < plan_il.size(); ++plan_step) {
        const int il     = plan_il[plan_step];
        const int plan_p = plan_pass[plan_step];

        if (loop_dbg) {
            LLAMA_LOG_INFO("LOOPDBG step %zu layer %d pass %d n_tokens %lld\n",
                    plan_step, il, plan_p, (long long) n_tokens);
        }

        if (plan_p >= 0 && (plan_step == 0 || plan_pass[plan_step - 1] != plan_p)) {
            if (plan_p == 0) {
                loop_anchor = inpL;
            } else {
                pass_out = inpL;                      // S_{p-1}
                std::swap(pass_in_cur, pass_in_prev); // per-block inputs of pass p-1
                pass_in_cur.assign(loop_width, nullptr);
                if (m35.loop_entry_a) {
                    inpL = build_entry(inpL, loop_anchor, plan_p - 1, loop_passes - 1 - plan_p);
                }
            }
        }
        if (plan_p > 0 && !m35.loop_mixers.empty() && pass_in_prev[il - loop_start] != nullptr) {
            inpL = build_mixer(inpL, pass_in_prev[il - loop_start], il - loop_start, plan_p - 1, loop_passes - 1 - plan_p);
        }
        if (plan_p >= 0) {
            pass_in_cur[il - loop_start] = inpL;
        }
        if (plan_last[plan_step]) {
            res->t_layer_inp[il] = inpL;
        }

        static const char * env_moe_skip = getenv("LLAMA_MOE_PREFILL_SKIP_LAYER");
        static const char * env_moe_min_tok = getenv("LLAMA_MOE_PREFILL_SKIP_MIN_TOKENS");
        static const char * env_moe_adaptive = getenv("LLAMA_MOE_PREFILL_ADAPTIVE");
        const int skip_layer = env_moe_skip ? atoi(env_moe_skip) : 0;
        const int min_tokens = env_moe_min_tok ? atoi(env_moe_min_tok) : 32;
        int eff_skip_layer = skip_layer;
        if (env_moe_adaptive && atoi(env_moe_adaptive) > 0 && skip_layer > 0) {
            if (n_tokens < 256) {
                // High-complexity / delicate boundary region: conservative preset (layer 32)
                eff_skip_layer = std::max(skip_layer, 32);
            }
        }
        static const char * env_kv_proj = getenv("LLAMA_MOE_KV_PROJECTOR");
        const bool use_kv_proj = env_kv_proj && (strcmp(env_kv_proj, "0") != 0 && strcmp(env_kv_proj, "false") != 0 && strcmp(env_kv_proj, "off") != 0);

        const bool is_skip_layer = (eff_skip_layer > 0 && il >= eff_skip_layer && n_tokens > min_tokens);

        ggml_tensor * inpSA = inpL;

        if (is_skip_layer && use_kv_proj) {
            // TRUE KV PROJECTOR: Bypasses O(N^2) self-attention matrix multiplication for prefill tokens.
            // Synthesizes this layer's Keys and Values directly into ctx->kv_self using layer-specific QKV weights.
            if (!hparams.is_recr(il)) {
                build_projected_kv(inp->get_attn(), inpL, inp_pos, sections, il);
            }
            // Pass residual stream through attention stage
            cur = inpSA;
        } else {
            cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            // Determine layer type and build appropriate attention mechanism
            if (hparams.is_recr(il)) {
                // Linear attention layer (gated delta net)
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                // Full attention layer
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
            }

            if (il == n_layer - 1 && inp_out_ids && cparams.embeddings_nextn_masked) {
                cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            // Residual connection
            cur = ggml_add(ctx0, cur, inpSA);
            cb(cur, "attn_residual", il);
        }

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // MOE FFN layer
        static const char * env_moe_proj = getenv("LLAMA_MOE_PROJECTOR_MODE");
        const bool use_projector = (env_moe_proj && (strcmp(env_moe_proj, "shared") == 0 || strcmp(env_moe_proj, "1") == 0)) || use_kv_proj;

        static const char * env_exp_used = getenv("LLAMA_MOE_PREFILL_EXPERTS_USED");
        const int prefill_experts_used = env_exp_used ? atoi(env_exp_used) : -1;

        if (is_skip_layer) {
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            if (prefill_experts_used >= 0) {
                // Top-N Expert Sparsity: evaluate Shared Expert + N routed specialists (e.g. N=0, 2, 4, 6, 8)
                ggml_tensor * ffn_out = build_layer_ffn(attn_post_norm, il, prefill_experts_used);
                cur = ggml_add(ctx0, ffn_residual, ffn_out);
                cb(cur, "ffn_sparse_moe", il);
            } else if (use_projector) {
                // Shared Base MoE Projector: compute non-linear Shared Base FFN (1.0x capacity)
                // maintaining token representation geometry while bypassing the 8 heavy routed specialists
                ggml_tensor * ffn_proj = build_layer_projector_ffn(attn_post_norm, il);

                // MoE router gating modulation if moe_router mode is active
                if (env_kv_proj && strcmp(env_kv_proj, "moe_router") == 0 && model.layers[il].ffn_gate_inp != nullptr) {
                    ggml_tensor * r_logits = build_lora_mm(model.layers[il].ffn_gate_inp, attn_post_norm);
                    ggml_tensor * r_probs  = ggml_soft_max(ctx0, r_logits);
                    ggml_tensor * r_gate   = ggml_view_2d(ctx0, r_probs, 1, n_tokens, r_probs->nb[1], 0);
                    ffn_proj = ggml_mul(ctx0, ffn_proj, r_gate);
                }

                cur = ggml_add(ctx0, ffn_residual, ffn_proj);
                cb(cur, "ffn_proj_moe", il);
            } else {
                // Late-layer prefill skip: pass residual stream through to bypass heavy 8-expert MoE FFN.
                cur = ffn_residual;
                cb(cur, "ffn_skip_moe", il);
            }
        } else {
            // Post-attention norm
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            cur = build_layer_ffn(attn_post_norm, il);
            cb(cur, "ffn_out", il);

            // Residual connection for FFN - add to the tensor from before post_attention_layernorm
            cur = ggml_add(ctx0, cur, ffn_residual);
            cb(cur, "post_moe", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }

    if (loop_on && loop_cd != 0.0f && pass_out != nullptr) {
        // LoopCD-Hidden: extrapolate along the loop direction, then restore the
        // RMS of the final pass so the head sees the same scale as an unlooped run.
        ggml_tensor * h = ggml_add(ctx0, inpL, ggml_scale(ctx0, ggml_sub(ctx0, inpL, pass_out), loop_cd));
        h = ggml_mul(ctx0, h, ggml_div(ctx0, rms_tok(inpL), rms_tok(h)));
        cb(h, "loopcd_hidden", -1);
        inpL = h;
    }
    cur = inpL;

    // post-norm hidden state feeds both the LM head and the MTP seed below
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    // Narrow the final hidden state to the requested output rows. This must happen
    // after the last layer has run: cropping before it starves that layer's attention
    // of the tokens it still has to write to the KV cache.
    if (crop_before_nextn(inp_out_ids) || crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35moe::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn(ggml_tensor * cur, const int il, int n_experts_override) {
    // Check if this is an MoE layer
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    const int64_t actual_experts_used = (n_experts_override >= 0) ? n_experts_override : n_expert_used;

    ggml_tensor * moe_out = nullptr;
    if (actual_experts_used > 0) {
        moe_out =
            build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, actual_experts_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                nullptr, model.layers[il].ffn_gate_up_exps,
                model.layers[il].ffn_up_exps_s,
                model.layers[il].ffn_gate_exps_s,
                model.layers[il].ffn_down_exps_s,
                nullptr, nullptr, 1e-5f, &model.layers[il]);
        cb(moe_out, "ffn_moe_out", il);
    }

    // Add shared experts if present - following Qwen3Next reference implementation
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // Apply shared expert gating as in the reference implementation
        // The shared expert has its own gate that is sigmoided
        // Note: ffn_gate_inp_shexp is the shared expert gate (outputs 1 value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        if (moe_out != nullptr) {
            cur = ggml_add(ctx0, moe_out, ffn_shexp);
        } else {
            cur = ffn_shexp;
        }
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    GGML_ASSERT(cur != nullptr && "Cannot skip all experts if model has no shared expert");

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_projector_ffn(ggml_tensor * cur, const int il) {
    // Shared-Base MoE Projector: compute non-linear Shared Base FFN (1.0x capacity)
    // preserving token representation geometry while bypassing the 8 heavy routed specialists
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp_proj", il);

        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate_proj", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid_proj", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_proj_gated", il);

        return ffn_shexp;
    }
    return cur;
}

void llama_model_qwen35moe::graph::build_projected_kv(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             h_proj,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       target_layer) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Normalize h_proj using target_layer's attn_norm (standard Transformer input normalization)
    ggml_tensor * h_norm = build_norm(h_proj, model.layers[target_layer].attn_norm, nullptr, LLM_NORM_RMS, target_layer);
    cb(h_norm, "h_norm_proj", target_layer);

    // Qwen3.5 joint QKV projection from h_norm using target_layer's native projection weights
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[target_layer], h_norm,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            target_layer, false);
    cb(Kcur, "Kcur_proj", target_layer);
    cb(Vcur, "Vcur_proj", target_layer);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[target_layer].attn_k_norm, nullptr, LLM_NORM_RMS, target_layer);
    cb(Kcur, "Kcur_normed_proj", target_layer);

    // Reshape V
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE to K
    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );
    cb(Kcur, "Kcur_rope_proj", target_layer);

    // Store directly into KV cache for target_layer
    if (inp->self_k_rot) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot);
    }

    build_kv_store(inp->mctx, Kcur, Vcur,
            inp->get_k_idxs(), inp->get_v_idxs(),
            inp->self_tail_idxs, target_layer);
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 MoE
llama_model_qwen35moe::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35MOE MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35MOE MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj    && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm      && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm      && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp     && "MTP block missing ffn_gate_inp");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
        tok_embd = build_hadamard_inverse_embd(tok_embd_w, tok_embd);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    // MoE FFN — routed experts plus gated shared expert (mirrors qwen35moe).
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);
    cb(moe_out, "mtp_ffn_moe_out", il);

    if (layer.ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "mtp_ffn_shexp", il);

        ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "mtp_ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
    } else {
        cur = moe_out;
    }
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35MOE MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn= cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35MOE MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
