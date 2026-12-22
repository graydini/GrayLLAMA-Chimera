#!/usr/bin/env bash
# Download the Jeveration parts that GrayLLAMA does not redistribute and build the
# GGUF files used by the native tools/jeveration engine.
#
# It downloads the Jeveration checkpoint, TA-TiTok codec files and CLIP text tower
# from their upstream Hugging Face repositories at pinned revisions, then converts
# them to our Q8_0-quantized GGUF files (jeveration-head.gguf,
# jeveration-codec.gguf, jeveration-lora.gguf). Quantized GGUF files that already
# exist are reused as-is. It does NOT download the Qwen3.5-4B backbone: use a
# local Qwen3.5-4B GGUF already served by GrayLLAMA, or set
# JEVERATION_BACKBONE_GGUF to its path.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
DOWNLOADS_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/grayllama/Jeveration"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  cat <<EOF
Usage: scripts/download-jeveration.sh

Builds or reuses our Q8_0-quantized Jeveration GGUFs:
  jeveration-head.gguf, jeveration-codec.gguf, jeveration-lora.gguf

Environment overrides:
  JEVERATION_ROOT          where source weights/models are stored
  JEVERATION_GGUF_OUT      where the three GGUF files are written
  JEVERATION_BACKBONE_GGUF Qwen backbone GGUF (not downloaded by this script;
                           default: first local Qwen3.5-4B GGUF found)
  PYTHON                   Python interpreter (default: python3)

The script prints the JEVERATION_* variables to pass to llama-server when the
files are not at the default paths.
EOF
  exit 0
fi

if [ -z "${JEVERATION_ROOT:-}" ]; then
  if [ -d "$HOME/Jeveration" ]; then
    JEVERATION_ROOT="$HOME/Jeveration"
  else
    JEVERATION_ROOT="$DOWNLOADS_DIR"
  fi
fi

if [ -z "${JEVERATION_GGUF_OUT:-}" ]; then
  if [ -d "$HOME/jeveration-gguf" ]; then
    JEVERATION_GGUF_OUT="$HOME/jeveration-gguf"
  else
    JEVERATION_GGUF_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/grayllama/jeveration-gguf"
  fi
fi

CLIP_DIR="$JEVERATION_ROOT/models/clip"
CLIP_REPO="timm/vit_large_patch14_clip_336.openai"
CLIP_REV="81e38efc4637de5023b10e75a7f9bd1c6fa6b010"
JEVERATION_REPO="linlinlinlinsdada/Jeveration"
JEVERATION_REV="48c66dceebe76fbfa588072547d5360f8029ee29"

print_ready() {
  echo "Jeveration assets are ready:"
  echo "  export JEVERATION_HEAD=\"$JEVERATION_GGUF_OUT/jeveration-head.gguf\""
  echo "  export JEVERATION_CODEC=\"$JEVERATION_GGUF_OUT/jeveration-codec.gguf\""
  echo "  export JEVERATION_LORA=\"$JEVERATION_GGUF_OUT/jeveration-lora.gguf\""
  echo "  export JEVERATION_CLIP=\"$CLIP_DIR\""
}

have_head()  { [ -s "$JEVERATION_GGUF_OUT/jeveration-head.gguf" ] && [ "$(head -c 4 "$JEVERATION_GGUF_OUT/jeveration-head.gguf" 2>/dev/null)" = "GGUF" ]; }
have_codec() { [ -s "$JEVERATION_GGUF_OUT/jeveration-codec.gguf" ] && [ "$(head -c 4 "$JEVERATION_GGUF_OUT/jeveration-codec.gguf" 2>/dev/null)" = "GGUF" ]; }
have_lora()  { [ -s "$JEVERATION_GGUF_OUT/jeveration-lora.gguf" ] && [ "$(head -c 4 "$JEVERATION_GGUF_OUT/jeveration-lora.gguf" 2>/dev/null)" = "GGUF" ]; }
have_clip_tok() { [ -s "$CLIP_DIR/vocab.json" ] && [ -s "$CLIP_DIR/merges.txt" ]; }

NEED_HEAD=0; have_head || NEED_HEAD=1
NEED_CODEC=0; have_codec || NEED_CODEC=1
NEED_LORA=0; have_lora || NEED_LORA=1

if [ "$NEED_HEAD" -eq 0 ] && [ "$NEED_CODEC" -eq 0 ] && [ "$NEED_LORA" -eq 0 ] && have_clip_tok; then
  print_ready
  exit 0
fi

check_python_packages() {
  "$PYTHON" - "$@" <<'PY'
import importlib.util
import sys

missing = [name for name in sys.argv[1:] if importlib.util.find_spec(name) is None]
if missing:
    print("Missing Python packages: " + ", ".join(missing), file=sys.stderr)
    print("Install them, for example: python3 -m pip install " + " ".join(missing), file=sys.stderr)
    raise SystemExit(1)
PY
}

if [ "$NEED_HEAD" -eq 0 ] && [ "$NEED_CODEC" -eq 0 ] && [ "$NEED_LORA" -eq 0 ]; then
  check_python_packages huggingface_hub
else
  packages=(huggingface_hub torch numpy)
  if [ "$NEED_CODEC" -eq 1 ]; then
    packages+=(safetensors)
  fi
  check_python_packages "${packages[@]}"
fi

download_repo_files() {
  local repo="$1"
  local revision="$2"
  local dest="$3"
  shift 3

  local missing=()
  local file
  for file in "$@"; do
    if [ ! -s "$dest/$file" ]; then
      missing+=("$file")
    fi
  done

  if [ "${#missing[@]}" -eq 0 ]; then
    echo "already present: $repo -> $dest"
    return 0
  fi

  mkdir -p "$dest"
  "$PYTHON" - "$repo" "$revision" "$dest" "${missing[@]}" <<'PY'
import sys

from huggingface_hub import hf_hub_download

repo, revision, dest, *files = sys.argv[1:]
for name in files:
    path = hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=dest)
    print(f"downloaded {repo}/{name} -> {path}")
PY
}

BACKBONE_GGUF="${JEVERATION_BACKBONE_GGUF:-}"
if [ "$NEED_LORA" -eq 1 ]; then
  if [ -n "$BACKBONE_GGUF" ]; then
    if [ ! -s "$BACKBONE_GGUF" ]; then
      echo "JEVERATION_BACKBONE_GGUF does not exist: $BACKBONE_GGUF" >&2
      exit 1
    fi
  else
    backbone_dirs=("$JEVERATION_ROOT/models" "$HOME/models")
    for dir in "${backbone_dirs[@]}"; do
      [ -d "$dir" ] || continue
      for candidate in "$dir"/Qwen3.5-4B*.gguf; do
        [ -s "$candidate" ] || continue
        base="$(basename "$candidate")"
        case "$base" in
          *-of-*.gguf) continue ;;
        esac
        case "$base" in
          *[Mm][Mm][Pp][Rr][Oo][Jj]*) continue ;;
        esac
        BACKBONE_GGUF="$candidate"
        break
      done
      if [ -n "$BACKBONE_GGUF" ]; then
        break
      fi
    done
    if [ -z "$BACKBONE_GGUF" ]; then
      echo "No local Qwen3.5-4B backbone GGUF was found." >&2
      echo "This script does not download Qwen on purpose." >&2
      echo "Set JEVERATION_BACKBONE_GGUF to a local Qwen3.5-4B GGUF and run again." >&2
      exit 1
    fi
  fi
fi

# Upstream weights that we do not redistribute in this repository. Only the
# sources for missing quantized GGUFs are downloaded.
if [ "$NEED_HEAD" -eq 1 ] || [ "$NEED_LORA" -eq 1 ]; then
  download_repo_files "$JEVERATION_REPO" "$JEVERATION_REV" \
    "$JEVERATION_ROOT/weights" \
    jeveration.pt
fi

if [ "$NEED_CODEC" -eq 1 ]; then
  download_repo_files "$JEVERATION_REPO" "$JEVERATION_REV" \
    "$JEVERATION_ROOT/weights" \
    decoder512.pt source_decoder512.pt

  download_repo_files "turkeyju/tokenizer_tatitok_bl128_vq" "7650d466a955c754265d20e57513518a4e049f00" \
    "$JEVERATION_ROOT/models/tatitok" \
    config.json model.safetensors

  download_repo_files "$CLIP_REPO" "$CLIP_REV" \
    "$CLIP_DIR" \
    open_clip_model.safetensors open_clip_config.json config.json \
    vocab.json merges.txt tokenizer.json tokenizer_config.json special_tokens_map.json
fi

if ! have_clip_tok; then
  download_repo_files "$CLIP_REPO" "$CLIP_REV" \
    "$CLIP_DIR" \
    vocab.json merges.txt
fi

mkdir -p "$JEVERATION_GGUF_OUT"
export PYTHONPATH="$ROOT/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export JEVERATION_ROOT
export JEVERATION_GGUF_OUT
if [ "$NEED_LORA" -eq 1 ]; then
  export JEVERATION_BACKBONE_GGUF="$BACKBONE_GGUF"
  echo "using Qwen backbone: $BACKBONE_GGUF"
fi

for part in head lora codec; do
  case "$part" in
    head)  if [ "$NEED_HEAD" -eq 0 ];  then continue; fi ;;
    lora)  if [ "$NEED_LORA" -eq 0 ];  then continue; fi ;;
    codec) if [ "$NEED_CODEC" -eq 0 ]; then continue; fi ;;
  esac
  echo "building jeveration $part GGUF..."
  "$PYTHON" "$ROOT/conversion/jeveration.py" "$part"
done

print_ready
