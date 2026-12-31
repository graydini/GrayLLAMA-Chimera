# GrayLLAMA-Chimera

This started as a fork of BeeLlama, which is itself a fork of llama.cpp, and then it grew wild.

We've got Metal work — an AMD-first Metal backend with wave64 and wave32 kernels, ToshGEMM,
flash and sparse attention for GCN and Vega cards, and the Polaris paths that go with them.
We've got Westmere and pre-AVX CPU paths, so a 2010-era Xeon still runs this at a useful
speed. We've got native low-bit kernels on Vulkan, CUDA and Metal, including the ternary
types. And every model I want to try has a loader here: Maple, SenseNova Loop, Inkling 2,
Millie 2, MiniCPM5-MoE, Qwen, and the rest.

BeeLlama is the common ancestor. Its KV-cache work (KVarN, the precision tail, the low-bit
cache types) and its speculative decoding are still underneath all of this, and they still
work. The credit for those belongs to Anbeeld.

## What is in here

### Metal

- AMD-first Metal backend: host side, device discovery, discrete-GPU VRAM accounting.
- wave64 reductions and quant loads, plus wave64 and wave32 mat-vec with multi-column decode.
- ToshGEMM for wave32 and wave64, including the prefill tile that keeps a wave-wide shape on
  Polaris.
- Flash attention on AMD, wave64 prefill, sparse attention, and the logit softcap.
- Fusions: dense gate/up SwiGLU decode, the MoE router normalisation and shared-expert gate,
  mxfp4 decode with gpt-oss expert biases, and the Sinkhorn route of a loop model as one
  dispatch.
- Low-bit decode with fewer operations, PQ2_0 and PTQ1_0 prefill kernels, and a wave64 path
  that refuses the types it has no kernel for.

### CPU

- Westmere and pre-AVX paths (this is where the 2010 Xeons run).
- Token-batched K-quant dots for routed MoE prefill.
- CPU expert dot products and the 8-bit recurrent state.

### Vulkan

- Native PQ2_0 and PTQ1_0 ternary kernels for GCN, with the routed-MoE and quantise
  companions.
- GCN identified by wave size instead of a dot-product feature, so Polaris, Fiji and Tonga
  get the tuned paths.
- Device-local allocation on GCN instead of the host-visible BAR window.
- `MUL_MAT_ID` row tiles sized for skewed routing, and the large FWHT layers on their own
  kernels.
- Multi-column decode casts activations to F16 on GCN and sets GCN row tiles per quant
  family (8 rows for the IQ types, 2 for IQ1_M, 4 for standard quants).
- Tuning knobs: `GGML_VK_GCN_WARPTILE_{L,M,S}`, `GGML_VK_GCN_RM`, `GGML_VK_GCN_GDN`.

### CUDA

- PQ2_0 and PTQ1_0 ternary on cards below Ampere, with a planar-transposed activation layout
  and a small-batch kernel for Pascal.
- Neutrino-2 packed weights on Pascal and newer CUDA cards: trellis-coded expert mat-vec
  (`ggml_mul_mat_id_tb`), rotated low-bit attention and output tables.
- Dequant mat-vec on pre-dp4a cards, with a four-row block width.
- Narrower tiles for sparse Ampere experts, and tensor-split checkpoint reads.

### Models

- Maple-Preview: ternary 20B-A1B MoE with the 3:1 sliding-window hybrid.
- SenseNova Loop: a Qwen3.5-style hybrid that visits its middle blocks several times, with
  the two-stream hyper-connection mix.
- Inkling 2 and Inkling 2 Loop.
- Neutrino-2 packed: Fermion's compressed `inkling2_loop` weights (experts, attention and
  output table) loaded directly from the packed GGUF.
- Millie 2 types: `q1_sym32k` and `q4_sym16k`, with the Vulkan kernels.
- Muse-Glimmer 1.5: native text, vision and video support (`muse-glimmer` architecture,
  `conversion/muse_glimmer.py`, `muse-glimmer-1.5` projector), including Hadamard-folded
  `PTQ1_0` ternary GGUFs, with DFlash2 speculative drafting
  (`--spec-type draft-dflash2 --spec-draft-model <draft.gguf>`).
- NVIDIA Nemotron-Labs Dory 2.0: a looped hybrid GDN model with a native `dory2` architecture
  (`src/models/dory2.cpp`) and converter (`conversion/dory2.py`); the recurrent mixer uses a
  rectangular key/value state, and each loop is conditioned by the loop conditioner and seam
  tensors.
- T-NemoChonk Nano 95B-A7B Preview: a TernaryNet ternary MoE with the
  `mistral-large5` architecture (`src/models/mistral-large5.cpp`) and the
  `u27_1`/`t3_4`/`t3_2`/`u9_2` weight types; use `--cpu-moe` for the host
  experts and `--moe-cache-mib` for the GPU MoE cache.
- MiniCPM5-MoE.
- A runtime loop window: a plain Qwen3.5/3.6 GGUF can run a loop without a conversion step,
  either from the checkpoint's own keys or from `--loop-start/--loop-end/--loop-count`.

### LastKV

- LastKV lets Qwen4-35B-A3B handle much longer conversations without running out of memory for the model's conversation state (the KV cache). One layer stores the older context, and the other attention layers reuse that copy instead of each keeping a full copy of their own. Recent tokens and sink tokens stay local to each layer.
- Use it when long prompts or long chats do not fit in VRAM or RAM, or when you want to use that memory for a larger context or other work.
- Modes: `sliding_1c`, `blend`, and `sliding_1c_blend_1c`.
- Flags: `--lastkv`, `--lastkv-mode MODE`, `--lastkv-chunk-size N`,
  `--lastkv-sink N`, `--lastkv-donor LAYER`, `--lastkv-alphas FILE`.
- Example:
  `llama-cli -m Qwen4-35B-A3B.gguf --lastkv --lastkv-mode sliding_1c --lastkv-chunk-size 2048 --lastkv-sink 1024 --lastkv-donor 27 --lastkv-alphas lastkv_alphas.safetensors`.
- LastKV is by Zefan Cai: https://github.com/Zefan-Cai/LastKV.
  Weights: https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview.

### Server

- Automatic disk prompt cache (`--slot-save-auto`, `--slot-save-incremental`): the server saves
  prompt KV state to a shared directory and restores the longest verified prefix across
  requests, restarts and peer instances. Delta snapshots store only the new KV cells on a
  growing conversation, including hybrid and indexer models.
- `--moe-cache-profile` and `--moe-cache-slots`: the hot experts of a CPU-offloaded MoE stay
  resident on the GPU. `llama-moe-trace` records the profile.
- `--prefill-experts`, plus the Qwen late-layer prefill and KV-projector hooks.
- voxcpm audio: text to speech through the server, alongside chat.
- Native image generation: `POST /generate` and `POST /v1/generate` run on the loaded backbone
  in GrayLLAMA's own ggml stack, with no Python runner. The one engine supports two weight
  layouts: Jeveration parts (head, codec and LoRA GGUFs from `scripts/download-jeveration.sh`;
  a width bridge covers other backbone widths) and a single-file Teveration-2 model
  (`single.version`, all parts in one GGUF), selected with `JEVERATION_ENGINE=auto` (default),
  `jeveration` or `teveration`. Tasks: `text_to_image`, `image_to_image` and `dense`
  (Jeveration needs `--mmproj` for image input; a Teveration-2 file carries its own vision
  tower). The chat composer has a **Generate image** button, and a `generate_image` tool
  (off by default; enable it in the tools menu).
- Runtime personality directions (`--decensor`, `POST /decensor`, `POST /behavior`, and the
  **Reply behaviour** menu in the chat composer): per-layer projection maps steer the loaded
  model and are removed again without a reload. **Refusal ablation** (decensor) is from
  JakeATX/freeweights: the refusal-direction map is extracted on first enable and cached under
  `~/.cache/llama-decensor/` (or loaded from a GGUF file, `--decensor hf:REPO:FILE`, or
  `--decensor pull`); the on/off state is kept per model. The same menu has reply-habit maps
  (**No reasoning loops**, **No boilerplate**, **No emoji**), each with its own strength,
  cached with the decensor maps.
- MCP agent, reasoning budget, checkpoints, and requests that run together.

### Parallel constrained decisions (text and images)

`POST /decision` and `llama-parallel-decision` answer a fixed JSON schema in one batched
forward pass over several contexts. Each field's allowed values are scored as token paths
forking from the shared context KV cache, so all fields are answered in one `llama_decode`
and cannot see each other. Every field comes back with a probability, and the JSON object is
assembled by code, so it always matches the schema. Enable it with `--decision-seqs`, which
reserves the sequence slots the decisions need and switches the KV cache to unified so the
branches share the context's cells.

Contexts can carry images. `images` is positional alongside `contexts`: entry *i* belongs to
context *i*, and is a base64 string or an array of base64 strings (a data URL prefix is
accepted and stripped). The chunks are encoded through the same `mtmd` projector path as
`/v1/chat/completions`, in the same batched pass that scores the branches.

```sh
llama-server -m model.gguf -ngl 99 -fa on -c 32768 --decision-seqs 24 --port 8096

curl http://localhost:8096/decision -H "Content-Type: application/json" -d '{
  "instructions": "Answer each question about this support request from its state.",
  "schema": {
    "category": {"type": "enum", "choices": ["billing","technical","cancellation","other"],
                 "description": "What type of support request is this?"},
    "urgent":   {"type": "boolean", "description": "Does this need urgent handling?"}
  },
  "contexts": ["I was charged twice and need this fixed today."]
}'
```

`llama-parallel-decision` runs the same engine from the CLI. Schema types, the image
request, and the sequence budget a given architecture affords are in
[tools/parallel-decision/README.md](tools/parallel-decision/README.md).

## Where it came from

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — the engine, originally created by Georgi Gerganov
  and contributors.
- [BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp) — the common ancestor: KVarN KV
  cache, the precision tail, the low-bit cache types, adaptive draft control, loop protection.
  Its feature docs are still accurate for those parts.
- [JakeATX/freeweights](https://github.com/JakeATX/freeweights) by JakeATX — the runtime
  decensor: the projection control-vector modes, the decensor map extraction and cache,
  and the command-line flags. Ported into this fork with a server route and UI toggle.
- [DmitrofNETDev/Teveration-2](https://github.com/DmitrofNETDev/Teveration-2) — the
  Teveration-2 runtime files in `tools/jeveration/teveration_*` (Apache-2.0). The Jeveration
  head, codec and LoRA adapters are converted from the upstream Jeveration, TA-TiTok and CLIP
  checkpoints.
- The AMD Metal backend started in [ToshLLM](https://github.com/engeldlgado/toshllm) by
  Engelbert Delgado: the initial AMD-first Metal work (ToshGEMM, FA-AMD, the wave64 port).
  This fork adds kernel improvements on top of it. The MoE expert cache came from
  [GenerelSchwerz/llama.cpp](https://github.com/GenerelSchwerz/llama.cpp) and
  [ob7282/moe-kv-projector](https://github.com/ob7282/moe-kv-projector); the multimodal
  decision engine from [graydini/llama.cpp](https://github.com/graydini/llama.cpp) and
  [stamsam/llama.cpp](https://github.com/stamsam/llama.cpp).
- The automatic disk prompt cache is based on the original work by
  [F3zz1k](https://github.com/F3zz1k) in llama.cpp
  ([PR #24004](https://github.com/ggml-org/llama.cpp/pull/24004) and
  [PR #24003](https://github.com/ggml-org/llama.cpp/pull/24003)), modeled on
  [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
  and [SGLang RadixAttention](https://github.com/sgl-project/sglang). This fork extends it with
  incremental delta snapshots and wider memory-class support.

## Build

```sh
# macOS, Metal
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Linux, Vulkan (GCN cards)
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# CPU only, for a host without AVX
cmake -B build -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run it:

```sh
llama-server -m model.gguf --host 0.0.0.0 --port 8080 -c 16384 -ngl 99 --flash-attn on
```

See [docs/build.md](docs/build.md) for the backend pages and the rest of the flags.

## Documentation

- [BeeLlama feature and argument reference](docs/beellama-features.md) — inherited, still the
  reference for the KV cache flags.
- [Parallel constrained decisions](tools/parallel-decision/README.md)
- [Build docs](docs/build.md)
- [Server docs](tools/server/README.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)

## Support

If this saved you a day, you can put something back here:
[Support GrayLLAMA-Chimera](https://baje.us/pages/Pay)

## Licence

MIT, as llama.cpp. See [LICENSE](LICENSE).
