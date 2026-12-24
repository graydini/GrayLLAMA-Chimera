# Memory transplant state (work in progress on content)

## Result
- Plumbing passes: 20/20 router handoffs on port 9931 with no target re-prefill, prompt bytes match, all `ok`.
- Real router uses both pass (`REAL_USE_OK True`): wiki MCP Spark-to-Nanbeige skips 307/308 prompt tokens (99.7%, 18.6x prefill speedup); fast-to-big summarized slot skips 630/631 tokens (99.8%, 38.1x).
- Timing after moving apply into the runner: import (restore + GPU map apply) is 0.99-1.59 s on real uses, avg 2.77 s (max 4.43 s) across 20 handoffs; Python `apply` wall is 0. Prior path was ~32-36 s Python apply plus import.
- Content is still not fixed. Handoff text is wrong-topic/looping in both directions; real-use answers are meta/wrong-context ("What is the text's main topic?" / wrong context), even though cache reads are valid.

## Step 1: content curve
- Forward s2n (`handoff/content_curve_s2n_e2_n4.json`): truth-import parity matches normal baseline; N=0,4,8 match the full 5-token baseline `"\n\nThe water"`; N=12..32 become water-topic but change continuation to `" The water cycle ..."`; N=36,40 match baseline again; N=44 full adapted keeps only the first 4 tokens then says `"\n\nThe user"` instead of `"\n\nThe water"`. Forward content is lost in the top adapted layer group (layers 36-43) / output selection; lower layers mostly preserve the topic.
- Reverse n2s (`handoff/content_curve_n2s_e2_n4.json`): truth-import baseline is `"</think>It appears that..."`; N=4..28 change to `"</think>I notice..."` at layer 4 (prefix match 1). Reverse target baseline itself is a `"response"` loop, so this curve is relative to the truth-import reference.

## Step 2: attention-output fit target
- Forward attention-output Adam fit (`fit_attn.py`, target truth `kqv_out`/computed O): held-out e2 layer-average R2 0.3641 -> 0.4309 over 10 epochs on c1..c16; adapter `run/adapter_s2n_attn_grad_c16.gguf`, report `run/fit_s2n_attn_grad_c16.json`. Top layers 36-43 stay low (0.288-0.531).
- Forward closed-form K weighted + V attention fit (`fit_attn_kvclosed.py`): R2 0.3641 -> 0.3981, adapter `run/adapter_s2n_attn_kv_c16.gguf`. Attention-R2 gain did not restore content: GPU apply e2 gives `"\n\nThe following sentence is a paraphrase..."` (grad) / `"The following are the main points..."` (base), still meta/looping.
- Reverse closed-form K+V attention fit (`fit_attn_kvclosed.py`): R2 0.5884 -> 0.5972, adapter `run/adapter_n2s_attn_kv_c16.gguf`; K updates help few layers, V updates mostly rejected in favor of base. Content with this adapter collapses to `"***..."`; base reverse adapter (`run/adapter_n2s_kvc84.gguf`) still gives the better (right-topic but looping) `"I notice the text describes how the water..."`, so the base reverse adapter is kept for handoff/real-use tests.
- Diagnostic donor-layer search (`search_pair_attn.py`, top layers) did not find a better pairing that fixes attention R2 (base layer 36 R2 .305 vs best .368; other pairings mostly negative), so pairing is not the main limit.

## Step 3: drift test on already-mapped input
- `seq_drift_test.py` (reverse target, 28 layers, train c1..c16, val e2, ridge 100): raw donor-row average attention-output R2 0.4151; sequential fit using previous-layer mapped K/V + raw donor average R2 0.4339 (+0.019). Early layers improve by ~0.04-0.07 (layers 1-8), but layer 19 worsens (-0.072); report `handoff/seq_drift_test.json`. Small average gain; not adopted in the current runtime adapter format.

## Step 4: reverse hybrid truth groups
- Saved groups in `handoff/reverse_hybrid_groups_all.json`. Truth baseline content `"</think>It appears that..."`. Added truth layers 7-9 -> degenerate `"It seems like a"`, 10-13 -> stars. Single adapted layer tests: adapted layer 8 alone keeps a coherent water-cycle answer; adapted layers 7, 9, 10 break/loop; adapted layers 11-13 stay coherent-ish. Main reverse breakers are layers 7, 9 and 10; groups 7-9 and 10-13 both break.

## Step 5: runner GPU apply and reruns
- New `tools/memory-transplant/mt-gpu-apply.h` reads donor capture, aligns tokens, reads adapter GGUF tensors, unropes/re-ropes per GGUF metadata and applies per-layer K/V matrices on the GPU in the server at import. Server `/slots/0?action=import-kv` accepts optional `adapter`, `donor_gguf`, `target_gguf`; no Python apply step.
- Handoff rerun with forward attention-fit adapter and reverse base adapter: 20/20 ok, 20/20 no re-prefill; import avg 2.77 s; avg skipped prefill ~99.7%. Real uses: import 1.594 s / 0.988 s, donor prefill 0.223 s / 0.117 s, total handoff wall 3.03 s vs baseline 3.16 s on the fast-to-big scenario (generation dominates). Reports `handoff/router_handoff_results_final.json`, `handoff/router_real_use_results_final.json`.
- Content remains ungrounded; no sampling changes were made.

## State of adapters
- Forward: `run/adapter_s2n_attn_grad_c16.gguf` (attention-output fit, R2 .4309).
- Reverse: `run/adapter_n2s_kvc84.gguf` (base; attention-fit adapter R2 .5972 but content collapsed).
- Server on port 9931 runs the GPU-apply build; feature left ON.
