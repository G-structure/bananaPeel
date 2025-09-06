#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="assets/images"
PROMPTS_JSON="assets/prompts.json"
OUT_DIR="artifacts"

mkdir -p "$OUT_DIR"

uv run python -m banana_peel.eval_harness_gemini \
  --images "$IMAGES_DIR" \
  --prompts "$PROMPTS_JSON" \
  --out "$OUT_DIR"
