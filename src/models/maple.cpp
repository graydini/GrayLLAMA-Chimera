#include "models.h"

#include <cstdio>
#include <cstdlib>

namespace {

// Looped depth, after jasontitus/loopedqwen: the block is split into
//   prelude layers [0, start)     run once
//   core    layers [start, end)   run `passes` times
//   coda    layers [end, n_layer) run once
// Every extra pass re-enters from the prelude output ("anchor"). That is the
// unguided form of the reference wrapper: its gated workspace entry is
// zero-initialised, so with no trained adapter pass p >= 1 is bit-exactly the
// anchor again, i.e. plain layer re-execution.
//
// The reference gives every pass its own KV cache slots. Here the passes share
// the layer caches (a later pass overwrites the cells of the earlier one), so
// the advertised context still fits: at 256K an extra full-attention cache slot
// would cost ~285 MB per pass, and the 8 GB card has ~170 MB spare.
float maple_loop_cd_from_env() {
    const char * v = getenv("LLAMA_MAPLE_LOOP_CD");

    return v ? (float) atof(v) : 0.0f;
}

// per-token RMS of a [n_embd, n_tokens] tensor -> [1, n_tokens]
ggml_tensor * maple_rms(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * s = ggml_sqr(ctx, x);
    s = ggml_sum_rows(ctx, s);
    s = ggml_scale(ctx, s, 1.0f/(float) x->ne[0]);

    return ggml_sqrt(ctx, s);
}

} // namespace

void llama_model_maple::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all);

    // Optional looped depth. The maple GGUFs carry no loop.* keys, so the window
    // comes from the environment. The default [8, 16) is macro-blocks 2 and 3 of
    // the TTTF x 6 stack: the same quarter-depth core the reference wrapper loops.
    {
        const int n = (int) hparams.n_layer();
        int start  = 8;
        int end    = 16;
        int passes = 1;

        if (const char * v = getenv("LLAMA_MAPLE_LOOP_START"))  start  = atoi(v);
        if (const char * v = getenv("LLAMA_MAPLE_LOOP_END"))    end    = atoi(v);
        if (const char * v = getenv("LLAMA_MAPLE_LOOP_PASSES")) passes = atoi(v);

        if (start < 0 || start >= n || end <= start || end > n || passes <= 1) {
            if (passes > 1) {
                LLAMA_LOG_WARN("%s: ignoring loop window [%d, %d) x %d passes for %d layers\n",
                        __func__, start, end, passes, n);
            }
        } else {
            hparams.loop_start = (uint32_t) start;
            hparams.loop_end   = (uint32_t) end;
            hparams.loop_count = (uint32_t) passes;

            // stderr, not LLAMA_LOG_INFO: the library's INFO channel is filtered out in
            // this build, and the served depth is part of the measurement.
            fprintf(stderr, "%s: looping process: layers [%d, %d) x %d passes, loopcd omega = %.3f\n",
                    __func__, start, end, passes, maple_loop_cd_from_env());
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = LLM_TYPE_20B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_maple::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_exp = hparams.n_ff_exp();
    const int64_t head_dim = hparams.n_embd_head_k();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    if (n_expert == 0) {
        throw std::runtime_error("n_expert must be > 0 for Maple");
    }
    if (n_expert_used == 0) {
        throw std::runtime_error("n_expert_used must be > 0 for Maple");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_head * head_dim, n_head_kv * head_dim, n_head_kv * head_dim, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * head_dim, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {head_dim}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {head_dim}, 0);
        layer.ffn_norm    = create_tensor(tn(LLM_TENSOR_FFN_NORM,    "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_maple::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_maple::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_k();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v());

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int   loop_start  = (int) hparams.loop_start;
    const int   loop_end    = (int) hparams.loop_end;
    const int   loop_passes = hparams.loop_count > 1 ? (int) hparams.loop_count : 1;
    const float loop_cd     = loop_passes > 1 ? maple_loop_cd_from_env() : 0.0f;

    auto build_layer = [&](ggml_tensor * inpL, int il, bool last) -> ggml_tensor * {
        ggml_tensor * inpSA = inpL;

        ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            if (hparams.is_swa(il)) {
                const int64_t n_rot_l = hparams.n_rot(il);
                const float freq_base_l = model.get_rope_freq_base(cparams, il);
                const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot_l, rope_type, n_ctx_orig, freq_base_l,
                                     freq_scale_l, ext_factor, attn_factor, beta_fast, beta_slow);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot_l, rope_type, n_ctx_orig, freq_base_l,
                                     freq_scale_l, ext_factor, attn_factor, beta_fast, beta_slow);
            }
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            cb(cur, "attn_out", il);
        }

        if (last && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                1.0f,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il);
        cb(cur, "ffn_moe_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        return cur;
    };

    int il = 0;

    if (loop_passes > 1) {
        for (; il < loop_start; ++il) {
            inpL = build_layer(inpL, il, false);
        }

        ggml_tensor * anchor = inpL;
        ggml_tensor * m_prev = anchor;

        for (int p = 0; p < loop_passes; ++p) {
            const bool last_pass = p == loop_passes - 1;

            ggml_tensor * cur = anchor;
            for (int j = loop_start; j < loop_end; ++j) {
                // the output-row gather belongs to the model's last layer only
                cur = build_layer(cur, j, last_pass && j == n_layer - 1);
            }

            m_prev = inpL;
            inpL   = cur;
        }

        if (loop_cd != 0.0f) {
            // LoopCD-Hidden (arXiv:2610.02185): extrapolate along the loop
            // direction, then restore the RMS of the final pass output.
            ggml_tensor * h = ggml_add(ctx0, inpL, ggml_scale(ctx0, ggml_sub(ctx0, inpL, m_prev), loop_cd));
            h = ggml_mul(ctx0, h, ggml_div(ctx0, maple_rms(ctx0, inpL), maple_rms(ctx0, h)));
            inpL = h;
        }

        il = loop_end;
    }

    for (; il < n_layer; ++il) {
        inpL = build_layer(inpL, il, il == n_layer - 1);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
