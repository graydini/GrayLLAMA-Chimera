# Memory transplant (KV handoff)

Cross-model KV handoff study and tooling for the memory-transplant branch.

The pipeline moves the KV rows of a prompt that one model has already prefilled into a
different model, and predicts what the target model would have written there.

## Pieces

- `tools/memory-transplant/mt-kv.cpp` (target `mt-kv`)
  - `capture -m model.gguf -p prompt.txt -o DIR`: prefills the prompt (F16 KV, flash
    attention, non-transposed V), writes every attention layer's K/V rows for positions
    `0..N-1` as float32 (`k_lNNN.bin`, `v_lNNN.bin`) plus `manifest.json` with token ids,
    token pieces (hex) and layer shapes. Prompt length must fit the sliding window.
    Handles plain `llama_kv_cache` and `llama_kv_cache_iswa` (Spark uses the latter).
  - `inject -m target.gguf -p prompt.txt --kv-in DIR -o OUT`: prefills target tokens
    `0..N-2`, overwrites their rows with the adapted rows from `inject.cfg`, then decodes
    token `N-1` at position `N-1`. Writes `report.json` with KL, logit cosine, top-1 and
    top-5 against the normal target run (`truth`) and against a read/write-back control
    (`identity`, which must be exactly 0).
- `conversion/kv_transplant.py`
  - `study`: cross-model PlatoKeys checks on two captures of the same prompt. K is
    un-roped on both sides, V is position-free; reports per-layer RMS, held-out Ridge
    token cosine and R2, and mean values.
  - `fit`: per target layer closed-form Ridge maps donor un-roped K -> target un-roped K
    and donor V -> target V, with depth-proportional layer pairing (target layer `t` ->
    donor layer `floor((t+0.5)*D/T)`). Exports `kv_transplant` GGUF and verifies the
    readback is bit-identical to the fit.
  - `apply`: aligns target tokens to donor rows over shared UTF-8 byte ends (the
    `jeveration_bridge.py` rule), maps un-roped donor K, then re-ropes with the target
    layer's RoPE at target positions; maps V directly. Writes `inject.cfg` and binaries for
    `mt-kv inject`.
- RoPE specs come from the GGUF: Spark is `LLAMA_ROPE_TYPE_NEOX` (half-split pairs,
  per-layer SWA/full dims and bases from the sliding-window pattern), Nanbeige is
  `LLAMA_ROPE_TYPE_NORM` (adjacent pairs, full dims).

## Build

`mt-kv` needs internal `llama_kv_cache` symbols, so link it against a static llama build:

```
cmake -G Ninja -S . -B build-mt -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
ninja -C build-mt mt-kv
```

Python needs the repo's `gguf-py` on `PYTHONPATH`.

## Smallest test (Spark -> Nanbeige, and reverse)

```
SP=../models/Spark-X2.6-1.7B-noloop-headrow-Q4_K_M.gguf
NB=../models/Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf
W=../tmp/mtwork

# calibration captures: same prompt text, both tokenizers
build-mt/bin/mt-kv capture -m $SP -p $W/c1.txt -o $W/spark_c1 --ctx 512
build-mt/bin/mt-kv capture -m $NB -p $W/c1.txt -o $W/nanbeige_c1 --ctx 512

python conversion/kv_transplant.py fit --donor-gguf $SP --target-gguf $NB \
  --donor-captures $W/spark_c1 ... --target-captures $W/nanbeige_c1 ... \
  --out $W/adapter_s2n.gguf --report-json $W/fit_s2n.json

# held-out prompt captures
build-mt/bin/mt-kv capture -m $SP -p $W/e2.txt -o $W/spark_e2 --ctx 512
build-mt/bin/mt-kv capture -m $NB -p $W/e2.txt -o $W/nanbeige_e2 --ctx 512

python conversion/kv_transplant.py apply --adapter $W/adapter_s2n.gguf \
  --donor-capture $W/spark_e2 --target-capture $W/nanbeige_e2 \
  --donor-gguf $SP --target-gguf $NB --out $W/inject_s2n_e2

build-mt/bin/mt-kv inject -m $NB -p $W/e2.txt --kv-in $W/inject_s2n_e2 \
  -o $W/eval_s2n_e2 --ctx 512 --save-logits
```

The normal target run is `truth`; the identity control rewrites the target's own rows
and must give `KL=0`, `cos=1`; the transplant run gives the measured gap.

## Router slot KV endpoints and runner GPU apply

The server exposes `/slots/{id}?action=export-kv` (save the slot's current raw K/V rows
to a capture directory) and `/slots/{id}?action=import-kv` (load a capture directory into
the slot without a target prefill). `import-kv` also accepts optional `adapter`,
`donor_gguf` and `target_gguf` fields: when an adapter is given, the server aligns the
donor capture to the target tokenizer and applies the per-layer K/V matrices on the GPU
inside the runner (`tools/memory-transplant/mt-gpu-apply.h`), so no Python apply pass is
needed. The map uses the adapter GGUF metadata and the RoPE specs read from the donor and
target GGUFs.

The adapter GGUF can also carry a small per-head residual MLP bridge on top of the
linear map. Its metadata keys are `kv_transplant.bridge=mlp_silu`,
`kv_transplant.bridge_nkv`, `kv_transplant.bridge_hd` and
`kv_transplant.bridge_hid`; per-layer tensors are `blk.N.mlp.w1k`, `w1v`, `b1`,
`w2k`, `w2v`, `b2k`, `b2v`. For each target KV head the GPU graph computes
`delta = W2 * silu(W1 * [K_h, V_h] + b1) + b2` and adds it to the base mapped K/V
rows; empty target rows keep the BOS constants. The forward bridge
(`run/bridge_s2n_mlp.gguf`) was trained on GPU by gradient on target attention
output MSE with 32 hidden units per head and raised held-out attention-output R2
from an average 0.386 to 0.725 over 44 layers. Content quality is still open:
short forward prompts improve (e2 is coherent on the water topic), while long/wiki
and reverse prompts still loop or miss the baseline answer. See the handoff
reports in `handoff/` for the current measurements.
