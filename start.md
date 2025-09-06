# Start Instructions (BananaPeel)

1) Read `AGENTS.md` and `plan.md` to internalize goals, constraints, EOT grid, and the dual-head loss approach. Skim `deepreach.md` for the rationale behind LA/LE and attention-early objectives.
2) Inspect the current code state briefly (`banana_peel/`, `scripts/`, `assets/`, tests) to understand what’s wired (hooks, surrogate, cloaker skeleton, metrics, UI) and what is pending.
3) Begin work on the next tasks from `plan.md` in order. Keep `plan.md` up to date as you progress (tick boxes, adjust “In progress”/“Next”).
4) Use uv commands for everything: `uv lock && uv sync`, `uv run …`. Keep runs deterministic (seeds and cuDNN flags) and log configs/EOT draws.
5) Prioritize minimal, localized changes; maintain passing tests; add tests only where they directly validate your changes.

## 🚀 Hackathon fast path (Nano‑Banana × HunyuanWorld) — READY!

✅ **Setup Complete**: HunyuanWorld-1.0 vendored, adapters created, UI integrated!

### Quick Start Commands

1) **Launch the Web UI** (immersive 3D viewer):
   ```bash
   ./scripts/launch_webui.sh
   # Open http://127.0.0.1:8000 in your browser
   ```

2) **Launch the Gradio UI** (traditional interface):
   ```bash
   uv run python -m banana_peel.ui --mode world
   ```

3) **Test Nano-Banana generation** (requires API key):
   ```bash
   export GEMINI_API_KEY=your_api_key_here
   uv run python scripts/nano_banana_smoke.py --prompt "isometric room with skylight"
   ```

4) **Test HunyuanWorld adapter** (mock mode works without models):
   ```bash
   uv run python adapters/hunyuan_world_runner.py --prompt "cozy studio" --out artifacts/hunyuan/scene_001 --lite
   ```

5) **Full HunyuanWorld setup** (for real 3D generation):
   ```bash
   ./scripts/hunyuan_setup.sh
   export HUGGINGFACE_TOKEN=your_token_here
   ```

### Interactive Pipeline
- **Upload face** → **Privacy cloak** → **Nano-Banana reference** → **HunyuanWorld 3D scene**
- Built-in metrics: LPIPS (visual fidelity) + InsightFace (identity protection)
- Mock mode available for demo without API credentials

### Original Development Path

Note: All user images are processed through the cloaker to reduce identity transfer; the UI enforces defensive‑only usage. Metrics (LPIPS/InsightFace) are cached to keep the loop responsive.

Once the above is complete, continue with the previously prioritized surrogate tasks (PixArt early‑step attention integration) to strengthen transfer and robustness.
