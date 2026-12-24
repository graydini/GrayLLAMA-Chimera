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

## Jeveration image generation

**Native Jeveration text-to-image runs inside GrayLLAMA's `llama-server` on the already-loaded
Qwen3.5-4B backbone.** Other backbones with a different hidden width can use the same head
through a fitted width bridge (two GGUF linear maps run in the native ggml graph). The
Jeveration image head, codec and LoRA adapter use GrayLLAMA's own ggml/llama.cpp stack: there
is no Python backend and no second model loader.

- Endpoints: `POST /generate` and `POST /v1/generate`. Send `prompt` and optional `model`,
  `seed`, `width`, `height`; `task` defaults to `text_to_image`, or `image_to_image` when
  `image_b64` is supplied without `task`. `image_to_image` and `dense` accept an image without
  prompt text; only `text_to_image` requires a prompt. In router mode, `model` (or the legacy
  `backbone` field) selects the child backbone.
- Chat page: the composer has a **Generate image** button, and the `generate_image` chat tool
  lets the model generate images by itself. The tool is disabled by default, like the other
  optional tools; enable it in the tools menu for a chat or globally.
- Assets: Jeveration weights and companion codecs are not redistributed in this repository.
  Download and convert them with:

  ```sh
  scripts/download-jeveration.sh
  ```

  The script fetches the Jeveration checkpoint (`linlinlinlinsdada/Jeveration`), TA-TiTok
  (`turkeyju/tokenizer_tatitok_bl128_vq`) and CLIP (`timm/vit_large_patch14_clip_336.openai`)
  at pinned revisions, then builds our Q8_0-quantized `jeveration-head.gguf`,
  `jeveration-codec.gguf` and `jeveration-lora.gguf` with `conversion/jeveration.py`;
  quantized files that already exist are reused. It does **not** download Qwen: use the
  Qwen GGUF you already serve (the script finds a local `Qwen3.5-4B*.gguf`), or set
  `JEVERATION_BACKBONE_GGUF` to its path. Pass
  `JEVERATION_HEAD`, `JEVERATION_CODEC`, `JEVERATION_LORA` and `JEVERATION_CLIP` to the
  server if the files are not at the default paths.
- If image generation fails because these files are missing, the error names the missing
  files and tells you to run `scripts/download-jeveration.sh`.
- Width bridge for other backbones: the Jeveration head expects 2560-wide hidden states. When
  the active backbone has another width, the server skips the Qwen LoRA adapter and loads a
  bridge automatically if `JEVERATION_BRIDGE_DIR` (default
  `$HOME/jeveration-gguf`) holds `jeveration-bridge-<model>.gguf` or
  `<model>.gguf`, where `<model>` is the model alias or GGUF filename without `.gguf`. Set
  `JEVERATION_BRIDGE=/path/to/bridge.gguf` to force one bridge for the server. With no bridge,
  a width mismatch uses dimension pad/truncate and logs a warning. Fit a bridge between the
  Qwen3.5-4B+LoRA teacher and a target backbone with `conversion/jeveration_bridge.py`:
  collect hidden states with `llama-server --embeddings --pooling none` for both backbones
  (for the Qwen3.5-4B teacher also pass `--lora jeveration-lora.gguf`; the collector mirrors
  `/embeddings` special-token parsing and requests `/tokenize` with pieces to save UTF-8
  token spans), then run `fit --teacher <qwen.npz> --target <target.npz>
  --out <bridge.gguf>`. `fit` supports PlatoKeys-style float64 closed-form maps with
  `--method ridge|ridge_norm|procrustes|procrustes_norm|pca|pca_norm` (`--ridge`,
  `--pca-dim`; `pca`/`pca_norm` are PCA-Procrustes), aligns different tokenizers by shared
  UTF-8 byte-end boundaries (the PlatoKeys calibrate_comfy.py pairing), bakes the affine intercept
  `b = mu_y - W @ mu_x` into the F32 biases, exports Q8_0 weights in the existing bridge
  GGUF layout, and reports held-out token cosine, centered cosine, R², relative L2, norm
  ratio, channel-std correlation, and post-Q8 metrics (`--val-fraction`,
  `--report-json`).
- Native text-to-image is implemented. `image_to_image` (`hed`, `depth`, `colorize`, `anime`,
  `ghibli`, `watercolor`) and `dense` (Segmentation, Depth, Normals) use the server's loaded
  vision projector (`--mmproj`, through `mtmd`) and the Jeveration source decoder. Send `task`,
  `image_b64`, `i2i_task`, `caption`, `from_photo` and optional `seed`, `width`, `height`.
  The chat `generate_image` tool exposes the same settings for images attached in the chat.
  `from_photo=true` for `hed`/`depth` needs the external HED / Depth Anything annotators, which
  are not part of the native engine; it returns a 400 error asking for a prepared edge/depth map.

## Teveration-2 single-file image generation

**Teveration-2 is supported natively as a single GGUF file.** A Teveration-2 file
(`https://huggingface.co/DmitrofNET/Teveration-2`, metadata `single.version`) contains the
backbone, its LoRA adapter, the image head, decoder and CLIP text tower, and the vision tower
all in one file. When that file is the active model, `llama-server` runs `/generate` and
`/v1/generate` through GrayLLAMA's native Teveration engine, using the server's already
loaded backbone and the same GGUF for every other part. No Python runner is used.

- **The separate Jeveration parts are toggled off automatically.** With a single-file model
the server ignores `JEVERATION_HEAD`, `JEVERATION_CODEC`, `JEVERATION_LORA`, `JEVERATION_CLIP`,
`JEVERATION_BRIDGE`, `JEVERATION_BRIDGE_DIR` and the server's `--mmproj`: it does not load
or require them, and image input is decoded without an mtmd projector. The vision tower comes
from the file's `mmproj` part; a file without that part is text-to-image only.
- Set `JEVERATION_ENGINE=auto` (default) to select Teveration when the active model has
`single.version` and the Jeveration parts otherwise. `JEVERATION_ENGINE=teveration` or
`JEVERATION_ENGINE=jeveration` forces one engine. Responses include `"engine": "teveration"`
or `"engine": "jeveration"`.
- **Tasks:** `POST /generate` / `POST /v1/generate` accepts the same body as Jeveration:
`text_to_image` (`prompt`), `image_to_image` (`image_b64`, `i2i_task` one of `hed`, `depth`,
`colorize`, `anime`, `ghibli`, `watercolor`, optional `caption`) and `dense` (`image_b64`,
returns rendered Segmentation, Depth and Normals views). `seed`, `width` and `height` work
as before (`width`/`height` fit the 512×512 result after generation). Dense output is
returned at the uploaded picture size, capped at 1024 px on the long side. The chat
**Generate image** button and `generate_image` tool use the same endpoint.
- **Model file:** put the Teveration-2 GGUF in the router's `--models-dir` with a `.gguf`
filename so `/v1/models` lists it. If the file was saved as `Teveration-2.gguf?download=true`,
add a symlink `Teveration-2.gguf` to it (keeps the original download); add a router preset
with a small `ctx-size` (Teveration's backbone context is 1024 tokens) and `--models-max 1`
on the 1070. The server reserves the image + adapter + vision part sizes plus 2 GiB in the
fit target so automatic context fitting leaves room for them.
- **Runtime:** GPU only, no CPU fallback. The backbone context uses `n_ctx=1024`,
`n_batch=n_ubatch=512`, `n_outputs_max=432`, `embeddings_only=true` (no LM head); text tokens
use one position and image/decision embeddings use the three-axis `(t, h, w)` M-RoPE
positions; the decision block runs in one non-causal batch. Part filtering is done in
GrayLLAMA's GGUF loader (`gguf_set_part`), with automatic part selection in the model and
adapter loaders and around the shared mtmd vision loader for single-file models.
- **Knobs:** `TEVERATION_FLASH_ATTN=1` enables flash attention (plain attention by default);
`GGML_CUDA_Q_MMQ_MAX_BATCH` defaults to `0` for Teveration so Q4_0/Q8_0 adapter weights use
repeatable dequant + cuBLAS instead of MMQ tiles (set a batch size to re-enable MMQ);
`GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH` keeps GrayLLAMA's own PTQ1_0 default. The Teveration
runtime files (`tools/jeveration/teveration_*`) are ported from
`DmitrofNETDev/Teveration-2` (Apache-2.0).

## Dory 2.0 (Nemotron-Labs) support

**NVIDIA Nemotron-Labs Dory 2.0 is a native GrayLLAMA architecture.** The GGUF
architecture is `dory2`, loaded by `src/models/dory2.cpp`, and the converter is
`conversion/dory2.py`. No Python runner and no second model loader are used.

- The model is a hybrid: input layers, a recurrent block that is visited several times
  (`num_loops`), and output layers. The `layer_pattern` string marks attention (`*`),
  recurrent mixer (`M`) and feed-forward (`-`) layers. Attention KV is shared across
  loops only when `recurrent_kv_cache_mode = last_loop`; the GDN and convolution
  states stay per loop.
- Each loop is conditioned by the loop conditioner (gate and beta from the previous
  loop state) and the seam tensors: entry norm, entry gamma/beta, exit gate and the
  optional input mix.
- The recurrent mixer uses the householder GDN path with a rectangular state: the key
  width `S_k` and the value width `S_v` may differ. The GDN graph, the CPU kernel and
  the CUDA kernel carry `S_k` separately from `S_v`; other backends refuse the
  rectangular case instead of computing it wrong.
- The CPU `q5_K` token-batched dot kernel is fixed for the second 16-byte half (it read
  the wrong high bits), so quantized Dory prefill is correct on a CPU without AVX.
- Convert with `python convert_hf_to_gguf.py <checkpoint> --outfile dory2.gguf
  --outtype q8_0`, then quantize as usual. The Dory 2.0 chat template reads
  `enable_thinking`; pass `--reasoning off` when the server must return the answer in
  `content` instead of thinking text.
- On the r710 GTX 1070 the 4B Q4_K_M runs in the router with `ctx-size = 147456`,
  `parallel = 2`, q4_0 K/V, flash attention and `--decision-seqs 12`. It fits the 8 GiB
  card with about 1.7 GiB free.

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
- Tuning knobs: `GGML_VK_GCN_WARPTILE_{L,M,S}`, `GGML_VK_GCN_RM`, `GGML_VK_GCN_GDN`.

### CUDA

- PQ2_0 and PTQ1_0 ternary on cards below Ampere, with a planar-transposed activation layout
  and a small-batch kernel for Pascal.
- Dequant mat-vec on pre-dp4a cards, with a four-row block width.
- Narrower tiles for sparse Ampere experts, and tensor-split checkpoint reads.

### Models

- Maple-Preview: ternary 20B-A1B MoE with the 3:1 sliding-window hybrid.
- SenseNova Loop: a Qwen3.5-style hybrid that visits its middle blocks several times, with
  the two-stream hyper-connection mix.
- Inkling 2 and Inkling 2 Loop.
- Millie 2 types: `q1_sym32k` and `q4_sym16k`, with the Vulkan kernels.
- NVIDIA Nemotron-Labs Dory 2.0: a looped hybrid GDN model with its own `dory2` loader.
- MiniCPM5-MoE.
- A runtime loop window: a plain Qwen3.5/3.6 GGUF can run a loop without a conversion step,
  either from the checkpoint's own keys or from `--loop-start/--loop-end/--loop-count`.

### Server

- `POST /decision` and `llama-parallel-decision`: a fixed JSON schema answered in one batched
  forward pass over several contexts, text or images. Each field comes back with a
  probability.
- Automatic disk prompt cache (`--slot-save-auto`, `--slot-save-incremental`): the server saves
  prompt KV state to a shared directory and restores the longest verified prefix across
  requests, restarts and peer instances. Delta snapshots store only the new KV cells on a
  growing conversation, including hybrid and indexer models.
- `--moe-cache-profile` and `--moe-cache-slots`: the hot experts of a CPU-offloaded MoE stay
  resident on the GPU. `llama-moe-trace` records the profile.
- `--prefill-experts`, plus the Qwen late-layer prefill and KV-projector hooks.
- voxcpm audio: text to speech through the server, alongside chat.
- MCP agent, reasoning budget, checkpoints, and requests that run together.

## Where it came from

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — the engine.
- [BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp) — the common ancestor: KVarN KV
  cache, the precision tail, the low-bit cache types, adaptive draft control, loop protection.
  Its feature docs are still accurate for those parts.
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
