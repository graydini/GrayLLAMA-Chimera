# System-one three.js reaction (Bradley's recipe)

One-pass scene prediction on the Qwen3.5-4B-3D-Coder backbone: the prompt goes
through the backbone once, a small head predicts a fixed compact scene schema,
and the schema decodes to three.js HTML that renders in a browser.

One real path only: no routing to another model, no text-generation fallback,
no sampling tricks.  Missing head, width mismatch or head failure is a hard
error.

## Files

- `schema.md` — schema v2 layout (297 values), target extraction changes, and
  what is exact vs approximate.
- `dump_code_primitives.py` — executes each dataset three.js page in headless
  Chrome with the real three@0.160.0 module (renderer stubbed) and dumps the
  exact geometry constructors, world transforms and materials of the exported
  asset root -> `code_dumps_*.jsonl`.
- `extract_scenes.py` — code dumps + dataset -> `scenes.npz` (ids, prompts,
  splits, 297-float targets) + metadata/previews.  Aggregates repeated
  primitives, normalizes the asset frame, sorts slots top-to-bottom.
- `collect_hidden.py` — one pass of every prompt through the 3D coder
  (`/embeddings`, pooling none) -> `hidden.npz`.
- `train_head.py` — the cross-attention slot decoder head (schema v2,
  per-field heads).  Kept as the parametric baseline and documented in
  `head-report-decoder.json`; its renders still collapsed to pale vertical
  stacks because part-level fields are not predictable from the hidden state.
- `prototype_head.py` — the deployed prototype-memory head: trains the domain
  classifier, builds the training-split scene prototype memory, reports
  held-out per-field metrics, writes `threejs-head.gguf` and predicted
  validation targets (`head-report.json`).
- `render_scene.py` — decodes fields to three.js HTML, renders with headless
  Chrome (SwiftShader), compares to reference previews, builds comparison grid.
- Native serving: `GrayLLAMA-Chimera/tools/threejs/scene_head.cpp/.h`, wired
  into `server-jeveration.cpp` as `/generate` task `threejs_scene` (router
  proxies `/generate` to the loaded backbone child).

## Local data layout

`~/threejs-data/`:

- `data/`, `previews/`, `meshes/` — dataset parquet files.
- `three160/package/` — local three@0.160.0 (build + examples/jsm) for dumping pages.
- `code_dumps_train.jsonl`, `code_dumps_val.jsonl` — page dumps.
- `scenes.npz` (3918 x 297), `scenes.meta.json`, `previews-by-id/{train,validation}/<id>.png`.
- `hidden.npz` (3918 prompts, 115491 tokens, width 2560; full rows + last/mean pools).
- `threejs-head.gguf` (10.83 MiB prototype head), `head-report.json`,
  `head-pred-val.npz`; `threejs-head-decoder.gguf`,
  `head-report-decoder.json`, `head-pred-val-decoder.npz` (parametric attempt).
- `renders-router-v2/` (decoder head grid), `renders-router-v2-proto/`
  (deployed prototype head grid).
- `vendor/three.min.js` (three.js r128 for headless render).

Trained head is installed at `~/jeveration-gguf/threejs-head.gguf`
(`THREEJS_HEAD` overrides the path).

## Reproduce

```sh
PY=~/miniconda3/envs/vllm-env/bin/python
D=~/threejs-data
cd ~/GrayLLAMA-Chimera

# 1. execute the dataset three.js pages (train + validation)
$PY tools/threejs/dump_code_primitives.py --data-dir $D \
    --three-dir $D/three160/package --out $D/code_dumps_train.jsonl \
    --splits train --workers 20
$PY tools/threejs/dump_code_primitives.py --data-dir $D \
    --three-dir $D/three160/package --out $D/code_dumps_val.jsonl \
    --splits validation --workers 12

# 2. build schema v2 targets
$PY tools/threejs/extract_scenes.py --data-dir $D \
    --code-dumps $D/code_dumps_train.jsonl,$D/code_dumps_val.jsonl \
    --out $D/scenes.npz --previews-dir $D/previews-by-id

# 3. collect one-pass hidden states (server already has embeddings=on, pooling=none)
$PY tools/threejs/collect_hidden.py --url http://127.0.0.1:9931 \
    --model Qwen3.5-4B-3D-Coder.Q4_K_M --scenes $D/scenes.npz \
    --out $D/hidden.npz --batch 32

# 4. fit the deployed prototype-memory head (schema v2)
TORCH_THREADS=1 $PY tools/threejs/prototype_head.py --scenes $D/scenes.npz     --hidden $D/hidden.npz --out-head $D/threejs-head.gguf     --out-report $D/head-report.json --out-pred $D/head-pred-val.npz     --proj-dim 256 --domain-weight 1.0

# optional: the parametric slot-decoder attempt (kept for comparison)
TORCH_THREADS=1 $PY tools/threejs/train_head.py --scenes $D/scenes.npz     --hidden $D/hidden.npz --out-head $D/threejs-head-decoder.gguf     --out-report $D/head-report-decoder.json --out-pred $D/head-pred-val-decoder.npz     --proj-dim 256 --hidden-dim 192 --ff-dim 384 --depth 2 --dropout 0.1     --weight-decay 0.05 --tune-split 300 --epochs 25

cp $D/threejs-head.gguf ~/jeveration-gguf/threejs-head.gguf

# 5. prompt -> router -> fields -> three.js HTML -> render beside reference
$PY tools/threejs/render_scene.py --scenes $D/scenes.npz \
    --out-dir $D/renders-router-v2 --previews-dir $D/previews-by-id \
    --router-url http://127.0.0.1:9931 \
    --router-model Qwen3.5-4B-3D-Coder.Q4_K_M \
    --ids asset-000001,asset-000011,asset-000021,asset-000031
```

Router call:

```sh
curl -s -X POST http://127.0.0.1:9931/generate -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-4B-3D-Coder.Q4_K_M","task":"threejs_scene","prompt":"Create a merchant."}'
```

Returns `fields` (objects, camera, lights, background).
