# Nanobanna (BananaPeel) Commands

# Run Gemini smoke test against nano banna API
gemini-smoke:
    uv run python -m banana_peel.eval_harness_gemini --images assets/images --out artifacts --prompts assets/prompts.json --model gemini-2.5-flash-image-preview

# Run basic sanity check (local, no API)
sanity:
    uv run python scripts/quick_sanity.py

# Run evaluation with custom model
eval-model model="gemini-2.5-flash-image-preview":
    uv run python -m banana_peel.eval_harness_gemini --images assets/images --out artifacts --prompts assets/prompts.json --model {{model}}