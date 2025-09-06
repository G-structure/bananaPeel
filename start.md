# Start Instructions (BananaPeel)

1) Read `AGENTS.md` and `plan.md` to internalize goals, constraints, EOT grid, and the dual-head loss approach. Skim `deepreach.md` for the rationale behind LA/LE and attention-early objectives.
2) Inspect the current code state briefly (`banana_peel/`, `scripts/`, `assets/`, tests) to understand what’s wired (hooks, surrogate, cloaker skeleton, metrics, UI) and what is pending.
3) Begin work on the next tasks from `plan.md` in order. Keep `plan.md` up to date as you progress (tick boxes, adjust “In progress”/“Next”).
4) Use uv commands for everything: `uv lock && uv sync`, `uv run …`. Keep runs deterministic (seeds and cuDNN flags) and log configs/EOT draws.
5) Prioritize minimal, localized changes; maintain passing tests; add tests only where they directly validate your changes.

Hackathon fast path (Nano‑Banana × HunyuanWorld)
1) Read the new “Hackathon Pivot” sections in `AGENTS.md` and `plan.md`.
2) Vendor HunyuanWorld‑1.0:
   - Submodule: `git submodule add https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0 external/HunyuanWorld-1.0 && git submodule update --init --recursive`
   - Or subtree: `git subtree add --prefix=external/HunyuanWorld-1.0 https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0 main --squash`
3) Install deps and models for HunyuanWorld (see `scripts/hunyuan_setup.sh` once added), then smoke test:
   - `uv run python adapters/hunyuan_world_runner.py --prompt "cozy studio" --out artifacts/hunyuan/scene_001`
4) Configure Nano‑Banana Hackathon Kit credentials in `.env` and run a single generation:
   - `uv run python scripts/nano_banana_smoke.py --prompt "isometric room with skylight" --out artifacts/nano_banana/img_001.png`
5) Launch the world UI mode and iterate:
   - `uv run python ui.py --mode world`
   - Upload/choose a face image (cloaked by default), generate references via Nano‑Banana, update world via HunyuanWorld, and observe metrics.

Note: All user images are processed through the cloaker to reduce identity transfer; the UI enforces defensive‑only usage. Metrics (LPIPS/InsightFace) are cached to keep the loop responsive.

Once the above is complete, continue with the previously prioritized surrogate tasks (PixArt early‑step attention integration) to strengthen transfer and robustness.
