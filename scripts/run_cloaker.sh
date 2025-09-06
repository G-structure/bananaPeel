#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <input_image> [--extra-args...]"
  exit 1
fi

IMG="$1"; shift || true
OUT_NAME="$(basename "${IMG%.*}")_cloaked.png"
OUT_DIR="artifacts"
mkdir -p "$OUT_DIR"

uv run python -m banana_peel.cloaker \
  --in "$IMG" \
  --out "$OUT_DIR/$OUT_NAME" \
  --mode dct \
  --profile robust \
  --eps 0.0235 \
  --surrogate pixart \
  --manifest "$OUT_DIR/${OUT_NAME%.png}_manifest.json" \
  "$@"

echo "Cloaked image: $OUT_DIR/$OUT_NAME"
