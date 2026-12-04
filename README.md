# Anbeeld's BeeLlama.cpp

![BeeLlama.cpp logo](beellama.jpg)

BeeLlama.cpp (or just Bee) is a performance-focused llama.cpp fork for squeezing more speed and context out of local GGUF inference. It adds variance-normalized KV-cache quantization (KVarN), KV cache precision tail for recent tokens, low-bit cache types, adaptive draft control for speculative decoding, reasoning-loop protection, and more.

> Not quite a pegasus, but close enough.

[![Support my work!](https://anbeeld.com/images/support.jpg)](https://anbeeld.com/support)

This repository is a fork of [Anbeeld/beellama.cpp](https://github.com/Anbeeld/beellama.cpp). Everything in
[BeeLlama features](#beellama-features-from-anbeeld) is Anbeeld's work and unchanged here; the merge this fork
contributes is listed under [What this fork adds](#what-this-fork-adds) — a GPU-resident MoE expert cache, Qwen
prefill routing hooks, single-pass constrained decisions over text and images, the Maple and SenseNova Loop
architectures, and native low-bit backend kernels (Vulkan PQ2_0 and PTQ1_0 ternary, pre-dp4a CUDA dequant
mat-vec, Pascal PTQ1_0 ternary decode, token-batched K-quant CPU dots).

## BeeLlama features (from Anbeeld)

- **Variance-normalized KV-cache quantization (KVarN)**: provides higher precision at similar memory costs. Independent K and V bit widths at `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and `kvarn8`, set with `--cache-type-k` and `--cache-type-v`. Supports 64-, 128-, 256-, and 512-dimensional K/V heads.
- **KV cache precision tail**: keep most of the KV cache quantized while storing recent tokens in F16/BF16, enabled with `--kv-tail-tokens`. A single global softmax merges the quantized body and the precision tail under FlashAttention, without materializing the whole cache.
- **Sinkhorn-normalized quantization (SINQ)**: improves model quality using existing GGUF quantization recipes. Adding SINQ to Bartowski's [Qwen 3.5 9B](https://huggingface.co/Anbeeld/Qwen3.5-9B-GGUF-Bartowski-SINQ) and [Qwen 3.8 27B](https://huggingface.co/Anbeeld/Qwen3.8-27B-GGUF-Bartowski-SINQ) recipes resulted in up to 45% lower mean KLD.
- **Standard low-bit KV cache types**: `q2_0`, `q2_1`, `q3_0`, `q3_1`, `q6_0`, and `q6_1`, usable for either target or draft caches alongside the upstream `q4`/`q5`/`q8` types.
- **KVarN for speculative decoding**: compress supported owned MTP, DFlash, EAGLE3, and non-MLA DSpark caches independently of the target with `--spec-draft-type-k` and `--spec-draft-type-v`.
- **Independent draft micro-batch sizing**: MTP, DFlash, and other drafters get their own batch size setting, `-ubd`, which defaults to 128. This saves gigabytes of memory (especially with DFlash) with little to no performance loss.
- **Adaptive draft-max for DFlash**: adjusts the active draft horizon at runtime instead of using a fixed `--spec-draft-n-max`, comparing speculative throughput against a no-spec baseline.
- **Reasoning-loop protection**: the server detects repeated hidden reasoning and visible output, forcing reasoning to close or stopping generation when a loop triggers.
- **Reworked KV cache and prompt reuse**: transactional state restore, capability-aware speculative rollback, and reusable RAM snapshots. Cached prompts are selected by their safely restorable prefix.

For the full feature and public-repo comparison, read [docs/beellama-features.md](docs/beellama-features.md). For the complete argument reference, read [docs/beellama-args.md](docs/beellama-args.md).

## What this fork adds

- **MoE expert cache**: `--moe-cache-profile` and `--moe-cache-slots` keep the most frequently routed experts of CPU-offloaded MoE layers resident in GPU memory as per-layer packs, folding every cold expert id onto one zeroed slot so routing stays backend-agnostic. `llama-moe-trace` records the routing profile (`pos,layer,id0,...`) that selects the hot set, and `tools/moe-trace/simulate.py` scores candidate memory budgets before a slot count is committed.
- **Prefill routing hooks for MoE**: `--prefill-experts` routes fewer experts on multi-token (prefill) ubatches while decode keeps the model's native top-k. On Qwen3.5/3.6 MoE, the environment-only late-layer hooks (`LLAMA_MOE_PREFILL_SKIP_LAYER`, `LLAMA_MOE_PREFILL_SKIP_MIN_TOKENS`, `LLAMA_MOE_PREFILL_EXPERTS_USED`, `LLAMA_MOE_PROJECTOR_MODE`, `LLAMA_MOE_KV_PROJECTOR`, `LLAMA_MOE_PREFILL_ADAPTIVE`) bypass the routed FFN on late prefill layers and, with the KV projector, synthesize K/V straight into the cache instead of running the quadratic attention over the prompt.
- **Parallel constrained decisions**: `POST /decision` in `llama-server` — and `llama-parallel-decision` from the CLI — answers a fixed JSON schema in one batched forward pass. Each field's allowed values are scored as token paths forking from a shared trunk, so all fields are answered in a single `llama_decode`, every answer carries a probability, and the assembled object always matches the schema. Enabled with `--decision-seqs`; contexts can carry images through the same `mtmd` projector as `/v1/chat/completions`.
- **Maple-Preview architecture**: the ternary-weight 20B-A1B MoE reasoner, with its 3:1 sliding-window/gated-attention hybrid, per-head QK norm, and clamp-7 SwiGLU experts, including `conversion/maple.py` for Hugging Face to GGUF conversion. The loader consumes the per-expert `.scale` tensors the files carry (their experts are stored inflated by 1/scale) and folds the bias into the attention mask the iSWA flash path needs.
- **Millie 35B-A3B on Vulkan**: the 7 GB Qwen3.5-MoE pack uses two fork-only weight types, `q1_sym32k` (1.1875 bpw: eight 32-wide sub-blocks under one fp16 super-scale, 4-bit sub-scales) and `q4_sym16k` (4.625 bpw: eight 16-wide sub-blocks, pairwise nibbles, int8 sub-scales), kept at the ids 54/55 that produced the file, with `q2_sym32k4` (56) and the ternary `qt_ms32k4` (57) loading through the same reference code. Vulkan has dequant, mat-vec, routed-MoE (`mat_vec_id`) and tile (`mul_mm`) kernels for the two weights that make up the pack, and the routed path keeps the mat-vec kernel for any token count, so prefill at the default ubatch runs the whole prompt through it. Neither type has a CPU `GET_ROWS` kernel by design, which keeps every tensor of the model on the device. On an RX 580 the pack serves chat and `/decision` (median 0.76 s per decision at `--decision-seqs 3`) and scores 27/31 routes and 7/8 replies on the house task-suitability cases.
- **Runtime loop window**: `--loop-start`, `--loop-end` and `--loop-count` execute the trunk blocks `[start, end)` that many times. Every revisit is its own cache slot with its own attention KV, convolution and recurrent state while the weights are shared, so a looped checkpoint runs from its unmodified GGUF. The trailing NextN/MTP block moves behind the revisit slots, so the draft head still resolves after a looped trunk, and a grafted checkpoint that carries its own `loop.*` keys runs looped without flags. Qwen3.5 hybrids use the two-stream hyper-connection routers across the visits when the file carries them; Maple defaults to the quarter-depth core its reference wrapper loops, with LoopCD-Hidden extrapolation.
- **Chunked attention for prefill**: with `GGML_BONSAI_CHUNK_WIN` set, a query that sits at least `GGML_BONSAI_CHUNK_TAIL` (default 2048) positions behind the newest token of its sequence attends to the first `GGML_BONSAI_CHUNK_SINK` (default 64) tokens plus its own local window instead of the whole prefix. The newest tail keeps exact attention, so a decode step never takes the approximate path.
- **SenseNova Loop architecture**: `SENSENOVA_LOOP` runs a Qwen3.5-style hybrid whose middle block range is executed several times: the GGUF stores one copy of each looped physical layer, the graph visits it `loop.eval_count` times, and the visits share the weights while attention KV, convolution and recurrent state stay separate per execution slot. Inside the routed range a two-stream hyper-connection mixes the streams around attention and the FFN, with Sinkhorn-normalized mixing logits kept in FP32 through conversion and quantization. `conversion/sensenova_loop.py` converts the text model and its Qwen3-VL-based vision projector, and the optional MTP head loads and round-trips through GGUF.
- **Vulkan `MUL_MAT_ID` row tiles for skewed routing**: the row-tile count is derived from `nei0 * nei1` rather than `nei1` alone, so a single expert owning an entire (slot, token) row list — the shape the expert cache produces — dispatches across every tile.
- **Native PQ2_0 ternary kernels on Vulkan**: dequant and mat-vec for the 128-wide 2-bit ternary block, deliberately kept off the mmq type list, whose layout has no PQ2_0 (adding it produced wrong results). Without them every Bonsai 2 ternary matmul fell back to the CPU. On a Radeon MI25 the 9B went from PP 1.5 / TG 1.2 t/s to PP 209 / TG 23 t/s. The gfx900 pass then replaced the dense 4096x4096 f32 rotations of the wide FWHT layers with dedicated kernels (`fwht_large.comp`, n = 1024/2048/4096), folded ternary `-1` into a per-column `bsum`, and moved PQ2_0 workgroups to 8 rows: `llama-bench` tg128 47.3 → 50.2 t/s, MTP 48.3 → 56.4 t/s, greedy output byte-identical to the CPU backend.
- **PTQ1_0 ternary on Vulkan**: the gfx900 work above covered PQ2_0, and on AMD two things still forced every PTQ1_0 matvec onto the CPU. The architecture probe required `VK_KHR_shader_integer_dot_product`, which gfx6-gfx8 do not expose, so every Polaris/Fiji/Tonga card was reported as OTHER and none of the GCN tuning below was loaded; GCN is now identified by its wave size, and the dot-product properties only separate RDNA2 from RDNA3. The 128-wide ternary type then got its own Vulkan pipelines: `mul_mat_vec_ptq1_0.comp` reads each block once and folds the trits into the f32/f16 dot, with the routed-MoE (`mat_vec_id`) and `get_rows`/dequant companions. GCN also allocates device-local now instead of from the host-visible BAR window, a 256 MiB PCIe-mapped slice of VRAM that cost more than half of decode (9.5 vs 37.2 t/s on the 9B PQ2_0), and the token embedding stays on the GPU when the model is fully offloaded instead of being re-read over the host link every token. On a Polaris RX 580 the 27B PTQ1_0 decodes at 11.9 t/s at 32K context. `GGML_VK_GCN_WARPTILE_{L,M,S}`, `GGML_VK_GCN_RM` and `GGML_VK_GCN_GDN` re-tile the GCN paths for other cards.
- **PQ2_0 on CUDA below Ampere**: the PQ2_0 mmq configs and instances are compiled only for Ampere and newer, so the type is gated on the compiled arch and pre-Ampere cards serve it from the dequant mat-vec path instead of asserting with no tile selected.
- **Dequant mat-vec on pre-dp4a NVIDIA**: the dequant-then-mat-vec path is enabled for Q4_K/Q5_K/Q6_K on cards without dp4a (Maxwell and older), with a four-row block width that amortizes one dequant over four rows (~1.34x over one row on a GTX 750 Ti; eight rows regressed). `GGML_CUDA_DQ_ROWS` still overrides both.
- **PTQ1_0 ternary on pre-Ampere CUDA**: the 128-wide ternary type was gated behind `turing_mma_available()` for prefill and had no fast mat-vec, so Bonsai 2 27B decoded at 6.5 t/s on a GTX 1070: each thread read its `block_q8_1` activations as 32 scattered 4-byte loads out of 36-byte blocks, and the trit decode was repeated per output column. The activation layout is now written planar-transposed and a dedicated small-batch kernel consumes it, with `PTQ1_0` rows added to the Pascal DP4A mmq table so prefill stays on the tile path. The same 520-token prompt went pp 70.5 → 116.4 t/s and tg 6.5 → 14.4 t/s.
- **Token-batched K-quant dots**: q3_K, q4_K, q5_K, q6_K and iq4_xs dots share the weight-side decode across token groups of four or more, which is what routed MoE prefill produces (`tokens * top_k / experts` rows rarely reached the old eight-row batched path). Other architectures keep the plain loop, and the fallback is guarded so MSVC x86 builds link.
- **MTP draft context for decisions**: the draft context inherits the target's sequence ids, which include the branches `--decision-seqs` reserves, so it is sized for them; speculative decoding and parallel decisions share one server.

The first four of these are merged from [GenerelSchwerz/llama.cpp](https://github.com/GenerelSchwerz/llama.cpp)
(`moe-cache`), [ob7282/moe-kv-projector](https://github.com/ob7282/moe-kv-projector),
[graydini/llama.cpp](https://github.com/graydini/llama.cpp) (`multimodal-decision`), and
[stamsam/llama.cpp](https://github.com/stamsam/llama.cpp); the Vulkan row-tile fix was written here to make the
expert cache dispatch correctly, and so was the backend kernel work (PQ2_0 on Vulkan and CUDA, PTQ1_0 on Vulkan, the pre-dp4a dequant
mat-vec, the Pascal PTQ1_0 decode (its activation layout and small-batch kernel ported from
[PrismML-Eng/llama.cpp#218](https://github.com/PrismML-Eng/llama.cpp/pull/218)), and the
token-batched K-quant dots, plus the Millie sym quant types and their Vulkan pipelines), and the SenseNova Loop architecture came from SenseTime's implementation. Feature documentation for all of them is in the
[Merged feature usage](#merged-feature-usage) section below and in [docs/beellama-args.md](docs/beellama-args.md).

## KV Cache Quantization

K and V cache types are set independently with `--cache-type-k` and `--cache-type-v`. The research is covered in articles: [KVarN KV Cache: Implementation and Benchmarks](https://anbeeld.com/articles/kvarn-kv-cache-implementation-and-benchmarks), [KV Cache Precision Tail: Implementation and Benchmarks](https://anbeeld.com/articles/kv-cache-precision-tail-implementation-and-benchmarks), and [KV Cache Quantization Benchmarks: KVarN, Precision Tail](https://anbeeld.com/articles/kv-cache-quantization-benchmarks-kvarn-precision-tail).

### KV Cache Recommenation Ladder

The measurements come from Qwen 3.6 27B Q5_K_S at 64K context on Wikitext-2 raw with `-b 2048 -ub 512` on an RTX 3090. Median KLD is the primary quality metric; lower is better.

| K / V | Tail | Size | Size vs bf16 | Median KLD | 99.9% KLD | What it is for |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16 / bf16` | 0 | 4096 MiB | 100.0% | 0 | 0.000050 | Reference |
| `q8_0 / q8_0` | 1024 | 2272 MiB | 55.5% | 0.000897 | 0.087699 | Standard fidelity with a precision tail |
| `kvarn8 / kvarn8` | 1024 | 2256 MiB | 55.1% | 0.000871 | 0.087639 | Best measured quality below BF16 |
| `q8_0 / q8_0` | 0 | 2176 MiB | 53.1% | 0.000909 | 0.093029 | Standard fidelity |
| `q8_0 / q6_0` | 1024 | 2016 MiB | 49.2% | 0.000894 | 0.091098 | q8_0 quality within noise, 256 MiB less |
| `kvarn6 / kvarn6` | 1024 | 1744 MiB | 42.6% | 0.000879 | 0.084629 | High-end value pick |
| `kvarn6 / kvarn5` | 1024 | 1616 MiB | 39.5% | 0.000886 | 0.092778 | Much cheaper, almost as good |
| `kvarn5 / kvarn5` | 1024 | 1488 MiB | 36.3% | 0.000897 | 0.087666 | Highest value in the mid-range |
| `q5_0 / q4_1` | 1024 | 1440 MiB | 35.2% | 0.000966 | 0.089128 | Standard option when VRAM-constrained |
| `kvarn5 / kvarn4` | 1024 | 1360 MiB | 33.2% | 0.000936 | 0.089469 | Balanced default |
| `q4_0 / q4_0` | 1024 | 1248 MiB | 30.5% | 0.001057 | 0.104486 | Compact standard cache |
| `kvarn4 / kvarn4` | 1024 | 1232 MiB | 30.1% | 0.000994 | 0.090391 | Cleaner than q4_0 for less memory |
| `kvarn4 / kvarn3` | 1024 | 1104 MiB | 27.0% | 0.001112 | 0.113968 | Smallest recommended tier |
| `kvarn3 / kvarn3` | 1024 | 976 MiB | 23.8% | 0.001316 | 0.139558 | When the context must fit |
| `kvarn3 / kvarn2` | 1024 | 848 MiB | 20.7% | 0.002424 | 0.238780 | Emergency compression |
| `kvarn2 / kvarn2` | 1024 | 720 MiB | 17.6% | 0.003811 | 0.450496 | Last resort |

A 1024-token tail is a useful starting point for low-bit Qwen caches. Prefer more body precision when old and recent tokens matter equally; consider 2048 only when the newest two thousand tokens are genuinely the privileged working set. Standard caches generally have slightly faster prefill.

Gemma 4 needs a separate decision. Its 1024-token sliding window makes a 1024 tail exact across most layers, sharply changing memory and throughput. Standard `q8_0 / q8_0` without a tail is the safer Gemma default when throughput and older-context coverage matter, and the benchmark results recommend avoiding quantized KV cache when Gemma quality is non-negotiable.

### Standard-Only KV Cache Ladder

Use this generic fallback ladder when KVarN or precision tails are unavailable. It is based on the same Qwen 3.6 27B benchmark, with every standard cache row using tail 0.

| K / V | Size | Size vs bf16 | Median KLD | 99.9% KLD | What it is for |
| --- | ---: | ---: | ---: | ---: | --- |
| `bf16 / bf16` | 4096 MiB | 100.0% | 0 | 0.000050 | Reference |
| `q8_0 / q8_0` | 2176 MiB | 53.1% | 0.000909 | 0.093029 | Compression with minimal losses |
| `q8_0 / q6_0` | 1920 MiB | 46.9% | 0.000937 | 0.093575 | 256 MiB below q8_0 |
| `q6_0 / q6_0` | 1664 MiB | 40.6% | 0.000960 | 0.091134 | High-end value pick |
| `q6_0 / q5_0` | 1536 MiB | 37.5% | 0.001054 | 0.094670 | Balanced default |
| `q5_0 / q5_0` | 1408 MiB | 34.4% | 0.001154 | 0.097070 | Last tier before the cliff |
| `q5_0 / q4_1` | 1344 MiB | 32.8% | 0.001433 | 0.122096 | Default when VRAM-constrained |
| `q5_0 / q4_0` | 1280 MiB | 31.3% | 0.001516 | 0.121068 | 64 MiB cheaper, worse median |
| `q4_0 / q4_0` | 1152 MiB | 28.1% | 0.001846 | 0.154408 | Smallest recommended tier |
| `q4_0 / q3_0` | 1024 MiB | 25.0% | 0.003313 | 0.218912 | When the context must fit |
| `q3_0 / q3_0` | 896 MiB | 21.9% | 0.004696 | 0.304186 | Emergency compression |
| `q2_0 / q2_0` | 640 MiB | 15.6% | 0.019374 | 1.198902 | Last resort |

### KV Cache Type Reference

<details>
<summary><strong>All KV cache types available in BeeLlama</strong></summary>

| Type | Origin | bpv | Size vs bf16 |
| --- | --- | ---: | ---: |
| `q8_0` | upstream | 8.5 | 53.1% |
| `kvarn8` | Huawei / fork | 8.375 | 52.3% |
| `q6_1` | fork | 7.0 | 43.8% |
| `q6_0` | fork | 6.5 | 40.6% |
| `kvarn6` | Huawei / fork | 6.375 | 39.8% |
| `q5_1` | upstream | 6.0 | 37.5% |
| `q5_0` | upstream | 5.5 | 34.4% |
| `kvarn5` | Huawei / fork | 5.375 | 33.6% |
| `q4_1` | upstream | 5.0 | 31.3% |
| `q4_0` | upstream | 4.5 | 28.1% |
| `iq4_nl` | upstream | 4.5 | 28.1% |
| `kvarn4` | Huawei / fork | 4.375 | 27.3% |
| `q3_1` | fork | 4.0 | 25.0% |
| `q3_0` | fork | 3.5 | 21.9% |
| `kvarn3` | Huawei / fork | 3.375 | 21.1% |
| `q2_1` | fork | 3.0 | 18.8% |
| `q2_0` | fork | 2.5 | 15.6% |
| `kvarn2` | Huawei / fork | 2.375 | 14.8% |

Standard ratios come directly from each block format. KVarN ratios describe the compressed record body, including scale and zero-point metadata; the permanent exact sink, exact suffix, staging, and alignment add overhead.

</details>

## Installation

### Prebuilt

Current release binaries are on the [releases page](https://github.com/Anbeeld/beellama.cpp/releases).

| Platform | Backend | Asset suffix |
| --- | --- | --- |
| macOS arm64 | Metal | `bin-macos-arm64.tar.gz` |
| Ubuntu x64 | CPU | `bin-ubuntu-x64.tar.gz` |
| Ubuntu arm64 | CPU | `bin-ubuntu-arm64.tar.gz` |
| Ubuntu x64 | CUDA 12.4 | `bin-ubuntu-cuda-12.4-x64.tar.gz` |
| Ubuntu x64 | CUDA 13.3 | `bin-ubuntu-cuda-13.3-x64.tar.gz` |
| Ubuntu x64 | Vulkan | `bin-ubuntu-vulkan-x64.tar.gz` |
| Ubuntu x64 | ROCm 7.2 | `bin-ubuntu-rocm-7.2-x64.tar.gz` |
| Ubuntu x64 | SYCL | `bin-ubuntu-sycl-x64.tar.gz` |
| Windows x64 | CPU | `bin-win-cpu-x64.zip` |
| Windows x64 | Vulkan | `bin-win-vulkan-x64.zip` |
| Windows x64 | SYCL | `bin-win-sycl-x64.zip` |
| Windows x64 | CUDA 12.4 | `bin-win-cuda-12.4-x64.zip` |
| Windows x64 | CUDA 13.3 | `bin-win-cuda-13.3-x64.zip` |
| Windows x64 | HIP/Radeon | `bin-win-hip-radeon-x64.zip` |

Windows CUDA archives contain a `ggml-cuda.dll` backend; download the matching `beellama-<version>-cudart-win-cuda-*-x64.zip` runtime archive and extract it into the same folder. Windows SYCL and HIP archives ship as standalone packages with all required runtime DLLs bundled.

Docker images are published to `ghcr.io/anbeeld/beellama.cpp`:

| Image | Acceleration | Platforms |
| --- | --- | --- |
| `server`, `server-cpu` | CPU | linux/amd64, linux/arm64 |
| `server-cuda`, `server-cuda12` | CUDA 12.4 | linux/amd64 |
| `server-cuda13` | CUDA 13.3 | linux/amd64 |
| `server-rocm` | ROCm | linux/amd64 |
| `server-vulkan` | Vulkan | linux/amd64 |
| `server-sycl` | SYCL | linux/amd64 |

Building from source with `-DGGML_NATIVE=ON` *may* result in a *tiny* bit better performance, so it might still be a good idea to do that if/when you decide to use this fork long-term.

### CUDA Build

```bash
# Linux (GCC + CUDA)
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Windows (MSVC + CUDA)
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON ^
  -DGGML_CUDA_FA=ON ^
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# macOS (Metal)
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default CUDA FlashAttention build covers 50 standard cache pairs and 15 KVarN fast-decode pairs, including the homogeneous F16 and BF16 pairs needed by precision tails. Add `-DGGML_CUDA_FA_ALL_QUANTS=ON` to compile all 169 standard and 36 KVarN pairs, or `-DGGML_CUDA_KVARN=OFF` to build without KVarN kernels.

### Other Backends

Bee inherits llama.cpp backend support, including Metal, HIP, Vulkan, SYCL, BLAS, CANN, MUSA, OpenVINO, OpenCL, and RPC. Use the upstream-style build docs in [docs/build.md](docs/build.md) and backend-specific pages under [docs/backend](docs/backend).

## Common Commands

### Local CLI

```sh
llama-cli -m model.gguf
llama-cli -m model.gguf -cnv --chat-template chatml
llama-cli -m model.gguf -n 256 --grammar-file grammars/json.gbnf -p "Request: schedule a call at 8pm; Command:"
```

### OpenAI-Compatible Server

```sh
llama-server -m model.gguf --port 8080
llama-server -m model.gguf -c 16384 -np 4
llama-server -m model.gguf -md draft.gguf
```

### DFlash Speculative Decoding

```sh
llama-server -m target.gguf --spec-type draft-dflash \
  --spec-draft-model drafter.gguf \
  --spec-draft-ngl all \
  --spec-dm-controller profit \
  --flash-attn on --cache-type-k q5_0 --cache-type-v q4_1
```

DFlash1, DFlash2, and non-MLA DSpark can use an owned draft KVarN cache with
`--spec-draft-type-k/v kvarnN`. On capable CUDA devices, supported DFlash1/DFlash2
non-causal block attention consumes compressed KVarN records directly; unsupported
shapes and backends materialize the body. Multi-stream SWA draft caches retain
the materialized route; non-MLA DSpark stays materialized.

### KVarN Target Cache

```sh
# Balanced general starting point from the benchmark ladder
llama-server -m model.gguf --flash-attn on \
  --cache-type-k kvarn5 --cache-type-v kvarn4 \
  --kv-tail-tokens 1024
```

### KVarN Draft Cache

Model-backed speculative modes with an owned cache—draft-simple, EAGLE3,
audited Qwen MTP, DFlash1/DFlash2, and non-MLA DSpark—can select an independent
KVarN draft cache:

```sh
llama-server -m target.gguf --spec-type draft-dflash \
  --spec-draft-model dflash.gguf \
  --spec-draft-type-k kvarn4 --spec-draft-type-v kvarn2
```

The target and draft cache types are independent. A one-sided draft KVarN
selection promotes the other side to the same width with a warning. There is no
draft precision-tail option: the explicit draft tail request stays zero and
KVarN retains its intrinsic exact suffix of up to 128 tokens. The same draft
K/V pair applies to full-attention and SWA sub-caches. Gemma 4 MTP shares the
target cache, so configure target `--cache-type-k/v kvarn*` instead of a draft
cache type. Unclassified or shared-cache MTP architectures reject explicit
draft KVarN requests.

### Router Mode With Presets

```sh
llama-server --models-dir /path/to/models
llama-server --models-preset presets.ini
```

## Merged feature usage

### MoE Expert Cache

With the expert cache, only the experts a model rarely routes to stay in host
memory. Record the routing profile, size the hot set against the memory budget,
then run with those experts GPU-resident:

```sh
MOE_TRACE_OUT=routing.csv llama-moe-trace -m model.gguf -ngl 99 -ncmoe 99 -fa on \
  -p "prompt text" -n 512

python3 tools/moe-trace/simulate.py routing.csv --budgets 0.125,0.25,0.5

llama-server -m model.gguf -ngl 99 -ncmoe 99 \
  --moe-cache-profile routing.csv --moe-cache-slots 32
```

`--prefill-experts N` is the cheaper lever when the expert cache is off: prefill
ubatches route N experts, decode keeps the model's native top-k. The Qwen3.5/3.6
late-layer prefill and KV-projector hooks are environment-only and documented in
[docs/beellama-args.md](docs/beellama-args.md).

### Parallel Constrained Decisions

```sh
llama-server -m model.gguf -ngl 99 -fa on -c 32768 --decision-seqs 24 --port 8096

curl http://localhost:8096/decision -H "Content-Type: application/json" -d '{
  "instructions": "Answer each question about this support request from its state.",
  "schema": {
    "category": {"type": "enum", "choices": ["billing","technical","cancellation","other"],
                 "description": "What the request is about"},
    "urgent":   {"type": "boolean", "description": "Whether it must be handled today"}
  },
  "contexts": ["I was charged twice and need this fixed today."]
}'
```

Every field of the schema is scored in one forward pass and comes back with a
probability; the JSON is assembled by code, so it always matches the schema.
`llama-parallel-decision` runs the same engine from the CLI. See
[tools/parallel-decision/README.md](tools/parallel-decision/README.md) for the schema
types, image `contexts`, and the sequence budget a given architecture affords.

## Documentation

- [BeeLlama features and public repo diff](docs/beellama-features.md)
- [BeeLlama args reference](docs/beellama-args.md)
- [Parallel constrained decisions](tools/parallel-decision/README.md)
- [Build docs](docs/build.md)
- [BeeLlama release process](docs/release.md)
- [Server docs](tools/server/README.md)
- [Docker docs](docs/docker.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)

## Contributing

Keep PRs small and scoped. Run the narrowest relevant tests or benchmarks before opening a PR, and include the exact commands. For fork-specific changes, update the corresponding docs when behavior or args change.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for inherited llama.cpp contribution conventions and this fork's AI usage policy.

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - HTTP client/server library used by `llama-server` - MIT
- [stb-image](https://github.com/nothings/stb) - single-header image decoder used by multimodal code - public domain
- [nlohmann/json](https://github.com/nlohmann/json) - single-header JSON library - MIT
- [miniaudio.h](https://github.com/mackron/miniaudio) - single-header audio decoder - public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - process launching helper - public domain
- [Intel OpenVINO](https://github.com/openvinotoolkit/openvino) - frontend header used in OpenVINO backend (`ggml/src/ggml-openvino/openvino/frontend.h`) - Apache-2.0
- Intel SYCL/oneAPI - SYCL backend (`ggml/src/ggml-sycl/`) - Apache-2.0 WITH LLVM-exception

See the `licenses/` directory for full license texts.

[![Support my work!](https://anbeeld.com/images/support.jpg)](https://anbeeld.com/support)
