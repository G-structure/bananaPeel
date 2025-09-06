# Start Instructions (BananaPeel)

1) Read `AGENTS.md` and `plan.md` to internalize goals, constraints, EOT grid, and the dual-head loss approach. Skim `deepreach.md` for the rationale behind LA/LE and attention-early objectives.
2) Inspect the current code state briefly (`banana_peel/`, `scripts/`, `assets/`, tests) to understand what’s wired (hooks, surrogate, cloaker skeleton, metrics, UI) and what is pending.
3) Begin work on the next tasks from `plan.md` in order. Keep `plan.md` up to date as you progress (tick boxes, adjust “In progress”/“Next”).
4) Use uv commands for everything: `uv lock && uv sync`, `uv run …`. Keep runs deterministic (seeds and cuDNN flags) and log configs/EOT draws.
5) Prioritize minimal, localized changes; maintain passing tests; add tests only where they directly validate your changes.

Once the above is complete, continue with the currently prioritized task: wire PixArt attention maps and early-step signals into `AttentionEarlyStepLoss` for gradient contribution, preserve ring/EOT weighting, and log results cleanly.

