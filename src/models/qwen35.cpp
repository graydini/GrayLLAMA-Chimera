#include "models.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cstdlib>

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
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

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // Optional runtime loop window: execute the trunk blocks [loop_start, loop_end)
    // `loop_count` times. Every revisit is its own cache slot with its own KV, convolution and
    // recurrent state, placed after the physical blocks and aliasing their weights, so the same
    // GGUF runs looped without a conversion step. The slots are indexed by physical block, so
    // execution order lives in `loop_plan`.
    uint32_t loop_start_kv = 0, loop_end_kv = 0, loop_count_kv = 0;
    if (params.loop_count <= 1 &&
            ml.get_key(LLM_KV_LOOP_START, loop_start_kv, false) &&
            ml.get_key(LLM_KV_LOOP_END,   loop_end_kv,   false) &&
            ml.get_key(LLM_KV_LOOP_COUNT, loop_count_kv, false)) {
        // a grafted checkpoint carries its own window, so it runs looped without extra flags
        hparams.loop_start = loop_start_kv;
        hparams.loop_end   = loop_end_kv;
        hparams.loop_count = loop_count_kv;
    } else if (params.loop_count > 1) {
        hparams.loop_start = (uint32_t) params.loop_start;
        hparams.loop_end   = (uint32_t) params.loop_end;
        hparams.loop_count = (uint32_t) params.loop_count;
    }
    if (hparams.loop_count > 1) {
        const int32_t n_phys = (int32_t) hparams.n_layer();
        const int32_t start  = (int32_t) hparams.loop_start;
        const int32_t end    = (int32_t) hparams.loop_end;
        const int32_t count  = (int32_t) hparams.loop_count;
        if (start < 0 || end <= start || end > n_phys) {
            throw std::runtime_error(format("%s: invalid loop window [%d, %d) for %d blocks",
                    __func__, start, end, n_phys));
        }
        const uint32_t width = (uint32_t) (end - start);
        const uint64_t extra = (uint64_t) (count - 1) * width;
        const int32_t  nextn = (int32_t) hparams.n_layer_nextn;
        if (n_phys + extra + nextn > LLAMA_MAX_LAYERS) {
            throw std::runtime_error(format("%s: loop window needs %llu cache slots, the maximum is %d",
                    __func__, (unsigned long long) (n_phys + extra + nextn), LLAMA_MAX_LAYERS));
        }
        // The trailing NextN/MTP block keeps its place behind the trunk: it moves past the
        // revisit slots so that n_layer() stays the logical trunk and the draft head still
        // resolves to layers[n_layer()]. MTP stays usable on a looped trunk.
        for (int32_t s = 0; s < nextn; ++s) {
            const uint32_t dst = (uint32_t) (n_phys + extra + s);
            const uint32_t src = (uint32_t) (n_phys + s);
            hparams.n_head_arr[dst]        = hparams.n_head_arr[src];
            hparams.n_head_kv_arr[dst]     = hparams.n_head_kv_arr[src];
            hparams.n_ff_arr[dst]          = hparams.n_ff_arr[src];
            hparams.n_ff_exp_arr[dst]      = hparams.n_ff_exp_arr[src];
            hparams.n_expert_used_arr[dst] = hparams.n_expert_used_arr[src];
            hparams.is_swa_impl[dst]       = hparams.is_swa_impl[src];
            hparams.is_recr_impl[dst]      = hparams.is_recr_impl[src];
        }
        for (uint32_t s = 0; s < extra; ++s) {
            const uint32_t dst = (uint32_t) n_phys + s;
            const uint32_t src = (uint32_t) start + s % width;
            hparams.n_head_arr[dst]        = hparams.n_head_arr[src];
            hparams.n_head_kv_arr[dst]     = hparams.n_head_kv_arr[src];
            hparams.n_ff_arr[dst]          = hparams.n_ff_arr[src];
            hparams.n_ff_exp_arr[dst]      = hparams.n_ff_exp_arr[src];
            hparams.n_expert_used_arr[dst] = hparams.n_expert_used_arr[src];
            hparams.is_swa_impl[dst]       = hparams.is_swa_impl[src];
            hparams.is_recr_impl[dst]      = hparams.is_recr_impl[src];
        }
        hparams.n_layer_all   = (uint32_t) (n_phys + extra + nextn);
        hparams.loop_start    = (uint32_t) start;
        hparams.loop_end      = (uint32_t) end;
        hparams.loop_count    = (uint32_t) count;
        loop_slots            = (uint32_t) extra;

        layer_tensor_sources.resize(hparams.n_layer_all);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            layer_tensor_sources[il] = physical_layer(il);
        }

        // execution order: prelude, the window, its extra revisits, the postlude
        loop_plan.reserve(hparams.n_layer_all);
        for (int32_t il = 0; il < start; ++il) {
            loop_plan.push_back((uint32_t) il);
        }
        for (int32_t pass = 0; pass < count; ++pass) {
            for (uint32_t il = 0; il < width; ++il) {
                loop_plan.push_back(pass == 0 ? (uint32_t) start + il : (uint32_t) n_phys + (pass - 1)*width + il);
            }
        }
        for (int32_t il = end; il < n_phys; ++il) {
            loop_plan.push_back((uint32_t) il);
        }
        LLAMA_LOG_INFO("%s: loop window [%d, %d) x %d -> %u cache slots from %d physical blocks, %d NextN block(s) kept at slot %d\n",
                __func__, start, end, count, hparams.n_layer_all, n_phys, nextn, n_phys + (int32_t) extra);
    }

    // Optional mHC routers: two residual streams mixed in and out of every trunk block inside
    // [mhc_start, mhc_end). They travel with the checkpoint as hc_attn_fn/hc_ffn_fn, which is
    // how the trained loop control of a parent model is reused without a conversion step.
    uint32_t mhc_start = 0, mhc_end = 0, mhc_streams = 0, mhc_iters = 0;
    if (ml.get_key(ml.arch_name + ".mhc.start", mhc_start, false)) {
        ml.get_key(ml.arch_name + ".mhc.end",            mhc_end,     true);
        ml.get_key(ml.arch_name + ".mhc.streams",        mhc_streams, true);
        ml.get_key(ml.arch_name + ".mhc.iterations",     mhc_iters,   true);
        ml.get_key(ml.arch_name + ".mhc.pre_scale",      hparams.mhc_pre_scale,      false);
        ml.get_key(ml.arch_name + ".mhc.fixed_identity", hparams.mhc_fixed_identity, false);
        if (mhc_end <= mhc_start || mhc_end > hparams.n_layer() || mhc_streams != 2 ||
                mhc_iters == 0 || mhc_iters > 20) {
            throw std::runtime_error(format("%s: unsupported mHC configuration [%u, %u) streams=%u iters=%u",
                    __func__, mhc_start, mhc_end, mhc_streams, mhc_iters));
        }
        hparams.mhc_start              = mhc_start;
        hparams.mhc_end                = mhc_end;
        hparams.dsv4_hc_mult           = mhc_streams;
        hparams.dsv4_hc_sinkhorn_iters = mhc_iters;
        LLAMA_LOG_INFO("%s: mHC routers on physical blocks [%u, %u), %u streams, %u sinkhorn iterations\n",
                __func__, mhc_start, mhc_end, mhc_streams, mhc_iters);
    }
}

uint32_t llama_model_qwen35::physical_layer(uint32_t il) const {
    // logical trunk slots are the physical blocks followed by the revisit slots; the NextN
    // block(s) sit behind them and are their own physical block
    const uint32_t n_trunk = hparams.n_layer();
    if (loop_slots == 0 || il < n_trunk - loop_slots || il >= n_trunk) {
        return il;
    }
    const uint32_t width = hparams.loop_end - hparams.loop_start;
    return hparams.loop_start + (il - (n_trunk - loop_slots)) % width;
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);

        // if output is NULL, init from the input tok embed
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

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
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    // il is the cache slot, tid the physical block the tensors are named after
    auto load_block_mtp = [&](int il, int tid) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", tid), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", tid), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, tid, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", tid), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", tid), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", tid), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", tid), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", tid), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", tid), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", tid), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", tid), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", tid), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", tid), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", tid), { n_embd, n_vocab_out }, mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", tid), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        if (!layer_tensor_sources.empty() && layer_tensor_sources[i] != (uint32_t) i) {
            layers[i] = layers[layer_tensor_sources[i]];
        } else {
            load_block_trunk(i, trunk_flags);
        }
    }
    // the NextN block(s) follow the logical trunk: physical block n_layer_phys + s
    const int n_layer_phys = n_layer - (int) loop_slots;
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i, n_layer_phys + (i - n_layer));
    }

    if (hparams.mhc_end > hparams.mhc_start) {
        const int64_t n_route = hparams.mhc_fixed_identity ? 4 : 8;
        for (int il = 0; il < (int) hparams.n_layer(); ++il) {
            const uint32_t physical = physical_layer((uint32_t) il);
            if (physical < hparams.mhc_start || physical >= hparams.mhc_end) {
                continue;
            }
            if (!layer_tensor_sources.empty() && layer_tensor_sources[il] != (uint32_t) il) {
                // the revisit slot got a by-value copy of the physical layer before the routers
                // existed, so hand it the physical layer's routers explicitly
                layers[il].hc_attn_fn   = layers[physical].hc_attn_fn;
                layers[il].hc_attn_fn_b = layers[physical].hc_attn_fn_b;
                layers[il].hc_ffn_fn    = layers[physical].hc_ffn_fn;
                layers[il].hc_ffn_fn_b  = layers[physical].hc_ffn_fn_b;
                continue;
            }
            auto & layer = layers[il];
            layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "weight", il), { 2*n_embd, n_route }, trunk_flags);
            layer.hc_attn_fn_b = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "bias",   il), { n_route },           trunk_flags);
            layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "weight", il), { 2*n_embd, n_route }, trunk_flags);
            layer.hc_ffn_fn_b  = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "bias",   il), { n_route },           trunk_flags);
            for (const auto * router : { layer.hc_attn_fn, layer.hc_attn_fn_b, layer.hc_ffn_fn, layer.hc_ffn_fn_b }) {
                if (router && router->type != GGML_TYPE_F32) {
                    throw std::runtime_error("qwen35 mHC router tensors must be F32");
                }
            }
        }
    }
}

llama_memory_i * llama_model_qwen35::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // the dense MTP head uses a plain attention KV cache instead of the hybrid memory
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        memory_layers layers;
        layers.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };

        return create_memory_attn(params, cparams, layers);
    }

    return llama_model_base::create_memory(params, cparams);
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    graph_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    // A loop window executes the cache slots in `loop_plan` order instead of 0..n_layer.
    const auto & q35 = static_cast<const llama_model_qwen35 &>(model);
    int n_exec = q35.loop_plan.empty() ? n_layer : (int) q35.loop_plan.size();
    // LLAMA_LOOP_SKIP_PREFILL: a multi-token batch runs the trunk once and skips the loop
    // revisits; decode still runs the full plan. Probe switch, not a default.
    if (!q35.loop_plan.empty() && n_tokens > 1 && std::getenv("LLAMA_LOOP_SKIP_PREFILL")) {
        n_exec = std::min(n_exec, (int) (hparams.n_layer() - q35.loop_slots));
    }
    const bool has_mhc = hparams.mhc_end > hparams.mhc_start;
    // residual stream pair of the mHC blocks, live from the first router to the end of the window
    ggml_tensor * streams = nullptr;

    for (int ie = 0; ie < n_exec; ++ie) {
        const int il = q35.loop_plan.empty() ? ie : (int) q35.loop_plan[ie];
        const uint32_t physical = q35.physical_layer((uint32_t) il);
        const bool mhc = has_mhc && physical >= hparams.mhc_start && physical < hparams.mhc_end;
        const bool crop_last = ie == n_exec - 1 && crop_before_nextn(inp_out_ids);
        res->t_layer_inp[il] = inpL;

        if (mhc && physical == hparams.mhc_start) {
            // both streams start as copies of the residual; the routers diverge them
            streams = ggml_reshape_3d(ctx0, ggml_concat(ctx0, inpL, inpL, 0), n_embd, 2, inpL->ne[1]);
        }

        if (mhc) {
            routing attn_route = build_route(streams, model.layers[il].hc_attn_fn, model.layers[il].hc_attn_fn_b, il);
            cur = build_norm(attn_route.input, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_build_forward_expand(gf, cur);

            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
                if (crop_last) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
            } else {
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, crop_last ? inp_out_ids : nullptr, il);
            }

            if (crop_last) {
                streams = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0,
                        ggml_reshape_2d(ctx0, streams, 2*n_embd, streams->ne[2]), inp_out_ids), n_embd, 2, cur->ne[1]);
                attn_route.post = ggml_get_rows(ctx0, attn_route.post, inp_out_ids);
                if (attn_route.mix) {
                    attn_route.mix = ggml_get_rows(ctx0, attn_route.mix, inp_out_ids);
                }
            }

            streams = build_merge(streams, cur, attn_route);

            routing ffn_route = build_route(streams, model.layers[il].hc_ffn_fn, model.layers[il].hc_ffn_fn_b, il);
            cur = build_norm(ffn_route.input, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);
            cur = build_layer_ffn(cur, il);
            cb(cur, "ffn_out", il);
            streams = build_merge(streams, cur, ffn_route);

            ggml_tensor * stream_a = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], 0);
            ggml_tensor * stream_b = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], streams->nb[1]);
            cur = ggml_scale(ctx0, ggml_add(ctx0, stream_a, stream_b), 0.5f);
            cur = build_cvec(cur, il);
        } else {
            ggml_tensor * inpSA = inpL;

            cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_build_forward_expand(gf, cur);

            // Determine layer type and build appropriate attention mechanism
            if (hparams.is_recr(il)) {
                // Linear attention layer (gated delta net)
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
                if (crop_last) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
            } else {
                // Full attention layer
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, crop_last ? inp_out_ids : nullptr, il);
            }

            if (crop_last) {
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            // Residual connection
            cur = build_add_act(cur, inpSA);
            cb(cur, "attn_residual", il);

            // Save the tensor before post-attention norm for residual connection
            ggml_tensor * ffn_residual = cur;

            // Post-attention norm
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            // Dense FFN layer - without residual connection
            cur = build_layer_ffn(attn_post_norm, il);
            cb(cur, "ffn_out", il);

            // Residual connection for FFN - add to the tensor from before post_attention_layernorm
            cur = build_add_act(cur, ffn_residual);
            cb(cur, "post_ffn", il);

            cur = build_cvec(cur, il);
        }

        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }

    build_output(inpL, inp_out_ids);
}

void llama_model_qwen35::graph_base::build_output(ggml_tensor * cur, ggml_tensor * inp_out_ids) {
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// two-stream sinkhorn normalization of the four mHC mixing logits
static void qwen35_build_sinkhorn(ggml_context * ctx, ggml_tensor * mix[4], uint32_t iterations) {
    ggml_tensor * d0 = ggml_sub(ctx, mix[0], mix[1]);
    ggml_tensor * d1 = ggml_sub(ctx, mix[2], mix[3]);
    ggml_tensor * a = ggml_sub(ctx, ggml_softplus(ctx, ggml_neg(ctx, d1)), ggml_softplus(ctx, ggml_neg(ctx, d0)));
    ggml_tensor * b = ggml_sub(ctx, ggml_softplus(ctx, d1), ggml_softplus(ctx, d0));

    if (iterations > 1) {
        ggml_tensor * hi = ggml_add(ctx, ggml_relu(ctx, a), ggml_relu(ctx, b));
        ggml_tensor * lo = ggml_neg(ctx, ggml_add(ctx, ggml_relu(ctx, ggml_neg(ctx, a)), ggml_relu(ctx, ggml_neg(ctx, b))));
        ggml_tensor * range = ggml_sub(ctx, hi, lo);
        const float log_two = std::log(2.0f);
        ggml_tensor * power = ggml_scale_bias(ctx, ggml_neg(ctx, ggml_softplus(ctx, ggml_neg(ctx, range))), 1.0f, log_two);
        ggml_tensor * sum = nullptr;

        // Power the two-stream normalization map without replacing the finite iteration count by its limit.
        for (uint32_t n = iterations - 1; n; n >>= 1) {
            if (n & 1) {
                sum = sum ? ggml_sub(ctx,
                        ggml_add(ctx, sum, ggml_softplus(ctx, ggml_sub(ctx, power, sum))),
                        ggml_softplus(ctx, ggml_sub(ctx, ggml_add(ctx, sum, power), range))) : power;
            }
            if (n > 1) {
                power = ggml_scale_bias(ctx, ggml_sub(ctx, power,
                        ggml_softplus(ctx, ggml_sub(ctx, ggml_scale(ctx, power, 2.0f), range))), 1.0f, log_two);
            }
        }
        ggml_tensor * shift = ggml_sub(ctx, ggml_softplus(ctx, ggml_sub(ctx, sum, hi)), ggml_softplus(ctx, ggml_add(ctx, sum, lo)));
        a = ggml_add(ctx, a, shift);
        b = ggml_add(ctx, b, shift);
    }

    mix[0] = ggml_sigmoid(ctx, a);
    mix[1] = ggml_sigmoid(ctx, b);
    mix[2] = ggml_sigmoid(ctx, ggml_neg(ctx, a));
    mix[3] = ggml_sigmoid(ctx, ggml_neg(ctx, b));
}

llama_model_qwen35::graph::routing llama_model_qwen35::graph::build_route(
        ggml_tensor * residual, ggml_tensor * weight, ggml_tensor * bias, int il) {
    const int64_t nt = residual->ne[2];
    ggml_tensor * flat = ggml_reshape_2d(ctx0, residual, 2*n_embd, nt);
    flat = ggml_rms_norm(ctx0, flat, 1e-6f);
    ggml_tensor * logits = build_lora_mm(weight, flat);
    if (logits->op == GGML_OP_MUL_MAT) {
        ggml_prec_set_acc(logits, GGML_PREC_F32);
    }
    logits = ggml_add(ctx0, logits, bias);
    auto row = [&](int i) {
        return ggml_view_2d(ctx0, logits, 1, nt, logits->nb[1], i*logits->nb[0]);
    };

    routing result{};
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    result.input = ggml_add(ctx0, ggml_mul(ctx0, a, ggml_sigmoid(ctx0, row(0))), ggml_mul(ctx0, b, ggml_sigmoid(ctx0, row(1))));
    if (hparams.mhc_pre_scale != 1.0f) {
        result.input = ggml_scale(ctx0, result.input, hparams.mhc_pre_scale);
    }
    result.post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, 2, nt, logits->nb[1], 2*sizeof(float))), 2.0f);
    if (!hparams.mhc_fixed_identity) {
        ggml_tensor * mix[4];
        for (int i = 0; i < 4; ++i) {
            mix[i] = row(4 + i);
        }
        qwen35_build_sinkhorn(ctx0, mix, hparams.dsv4_hc_sinkhorn_iters);
        result.mix = ggml_concat(ctx0, ggml_concat(ctx0, mix[0], mix[1], 0), ggml_concat(ctx0, mix[2], mix[3], 0), 0);
    }
    cb(result.input, "mhc_input", il);
    return result;
}

ggml_tensor * llama_model_qwen35::graph::build_merge(
        ggml_tensor * residual, ggml_tensor * branch, const routing & route) {
    const int64_t nt = branch->ne[1];
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    ggml_tensor * next_a = a;
    ggml_tensor * next_b = b;
    if (route.mix) {
        auto mix = [&](int i) { return ggml_view_2d(ctx0, route.mix, 1, nt, route.mix->nb[1], i*sizeof(float)); };
        next_a = ggml_add(ctx0, ggml_mul(ctx0, a, mix(0)), ggml_mul(ctx0, b, mix(1)));
        next_b = ggml_add(ctx0, ggml_mul(ctx0, a, mix(2)), ggml_mul(ctx0, b, mix(3)));
    }
    ggml_tensor * post_a = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], 0);
    ggml_tensor * post_b = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], sizeof(float));
    a = ggml_add(ctx0, next_a, ggml_mul(ctx0, branch, post_a));
    b = ggml_add(ctx0, next_b, ggml_mul(ctx0, branch, post_b));
    return ggml_reshape_3d(ctx0, ggml_concat(ctx0, a, b, 0), n_embd, 2, nt);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph_base::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph_base::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return build_mul_act(normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        ggml_tensor *             inp_out_ids,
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
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = build_mul_act(cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_attn_linear(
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

    // beta and alpha stay F32: the delta net reads F32 gates
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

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

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph_base::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL,
        model.layers[il].ffn_gate, NULL,
        model.layers[il].ffn_down, NULL,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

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

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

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

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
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
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cur = build_mul_act(cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    cur = build_add_act(cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = build_add_act(cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.d2t) {
        GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0] && "QWEN MTP: selected LM head output dimension must match d2t draft vocabulary size");
    }
    // the logits stay F32: with d2t the LM head result is scattered before build_out_f32 sees it
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output_d2t", -1);
    }

    res->t_logits = cur;
}
