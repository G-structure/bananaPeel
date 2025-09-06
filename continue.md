# Next Task: Wire PixArt Attention Maps + Early-Step Loss (BananaPeel)

You are the coding agent for the BananaPeel repo. Before writing code:
- Carefully read `AGENTS.md`, `plan.md`, and `deepreach.md` to align with goals, constraints, EOT specs, and the dual-head loss design.
- Follow the uv workflow (pyproject/uv lock/uv sync, uv run), deterministic seeds, and logging rules.

Objective
- Make the PixArt-Σ surrogate contribute differentiable signals to the Attention/Early-Step defense head.

Key tasks
- Expose early-step tensors from PixArt-Σ via diffusers:
  - Capture averaged cross/self-attention maps from early layers per step (or a thin subset) with shapes compatible with `AttentionEarlyStepLoss`.
  - Obtain early-step weights (sigmas/timesteps) that reflect noise intensity; if exact sigmas are unavailable, use a principled proxy and document it.
  - If accessible, capture conditional vs unconditional score/velocity estimates to enable the CFG desync term.
- Wire these tensors into `AttentionEarlyStepLoss` so gradients flow to the perturbation in `banana_peel/cloaker.py` (replace the current diagnostic-only use).
- Maintain mask-boundary (ring) weighting and EOT; log sampler/CFG/EOT draws; add concise manifest fields for early-step loss.
- Keep changes minimal and localized; preserve existing tests and sanity scripts.

Acceptance criteria
- All tests pass (`uv run pytest -q`).
- `scripts/quick_sanity.py` still prints non-NaN attention stats and saves artifacts.
- `scripts/pixart_sanity.py` can run when weights are available; otherwise no-op with clear message.
- Running the cloaker with `--surrogate pixart` produces manifests that include per-step EOT draws and early-step loss logs; no NaNs; gradients flow (verify by checking `.backward()` path of early loss).

Implementation notes
- Prefer augmenting `banana_peel/surrogates.py` to expose stepwise attention and step weights through a clean API that the cloaker can call in differentiable mode.
- If diffusers/PixArt doesn’t expose true sigmas or scores, implement a reasonable proxy and clearly mark TODOs; do not block the rest of the wiring.
- Update/extend tests where reasonable (loss shapes/grad flow). Do not add heavy integration tests.
- Update `plan.md` after completing this task, marking boxes and listing any caveats, and keep the Makefile targets consistent.

Runbook (local)
- `make venv` (once), `uv run pytest -q`, `uv run python scripts/quick_sanity.py`
- `uv run python -m banana_peel.cloaker --in assets/images/alice.png --out artifacts/alice_cloaked.png --mode dct --eps 0.0235 --surrogate pixart --manifest artifacts/alice_manifest.json`

