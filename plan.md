# plan.md — BananaPeel execution plan (checklist for the coding agent) [diffusers](https://huggingface.co/docs/diffusers/en/index)

## Hackathon Pivot — Highest Priority (Google Nano‑Banana)

Context: We are entering the Google Nano‑Banana hackathon and will build an interactive “privacy‑preserving world editing” loop that combines Nano‑Banana image generation with HunyuanWorld‑1.0 world synthesis. BananaPeel cloaks must remain in‑the‑loop to degrade identity transfer while preserving visual fidelity.

Immediate Objectives (Day 0–2)
- [ ] Vendor HunyuanWorld‑1.0 into this repo (as `external/HunyuanWorld-1.0`) and pin a commit.
- [ ] Document setup for HunyuanWorld (model weights, env vars, GPU flags) and add `scripts/hunyuan_setup.sh` for reproducible install via `uv` where possible.
- [ ] Smoke‑test HunyuanWorld locally: run a minimal scene/world generation and save outputs to `artifacts/hunyuan/`.
- [ ] Add adapter: `adapters/hunyuan_world_runner.py` to expose a simple Python API/CLI that given prompts and reference images generates/updates a world.

Interactive Loop (Day 2–3)
- [ ] Integrate Google Nano‑Banana Hackathon Kit auth and API calls; add `scripts/nano_banana_smoke.sh` and `.env` keys (no secrets in git).
- [ ] Fast feedback loop: UI path “Generate world → edit → re‑render” where reference images are produced by Nano‑Banana and the world update is driven by HunyuanWorld.
- [ ] Wire BananaPeel cloaker pre‑processing: any user‑supplied face images pass through `cloaker.py` before being used as references.

Metrics & Safety (Day 3–4)
- [ ] Expand metrics to cover the interactive loop: LPIPS on unedited frames, InsightFace on edited frames; cache and log per‑iteration.
- [ ] Add safety/consent checks in UI: PII scrub, EXIF removal, explicit “defensive cloak only” gating; reject deepfake/impersonation prompts.
- [ ] Robustness grid on rendered frames: JPEG/resize/crop/color jitter EOT run over one short session; produce a summary table.

Polish & Submission (Day 4–5)
- [ ] Demo presets (Fast/Robust) for the loop; artifact browser with per‑step metrics.
- [ ] README/start.md refresh with hackathon framing, commands, and a 5‑minute quickstart.
- [ ] Record a short walkthrough (script + screen captures) and prepare submission bundle.

Command Quickstarts (reference)
- Clone vendor repo (submodule or subtree):
  - `git submodule add https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0 external/HunyuanWorld-1.0 && git submodule update --init --recursive`
  - or subtree: `git subtree add --prefix=external/HunyuanWorld-1.0 https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0 main --squash`
- Hunyuan smoke:
  - `uv run python adapters/hunyuan_world_runner.py --prompt "cozy studio" --out artifacts/hunyuan/scene_001`
- Nano‑Banana smoke (from hackathon kit):
  - `uv run python scripts/nano_banana_smoke.py --prompt "isometric room with skylight" --out artifacts/nano_banana/img_001.png`
- Full loop:
  - `uv run python ui.py --mode world` then iterate: generate → edit → re‑render.

Risks & Mitigations
- HunyuanWorld model download size/GPU memory: provide low‑VRAM config and smaller scene presets.
- API rate/latency for Nano‑Banana: cache generated references; enable offline placeholders for demos.
- Safety: enforce defensive‑only usage in UI and eval harness.


## Status update (scaffold pass)

Done
- Package scaffold created: banana_peel/ with hooks, losses (skeleton), cloaker (pixel + DCT param), diffjpeg wrap, metrics (stubs), eval harness (mock), ui, assets/prompts.json, scripts/quick_sanity.py, Makefile, pyproject.toml, README.
- Env via uv: `uv lock && uv sync` working; `make venv` updated to use uv; Diff-JPEG added to pyproject; sanity script runs under `uv run`.
- Hooks capturing early-step attention proxies + seam ring mask; `scripts/quick_sanity.py` prints non-NaN stats and writes 3 artifacts.
- PixArt attention wiring: added surrogate wrapper + attention tensor hooks; `scripts/pixart_sanity.py` saves early-step stats; cloaker logs `attn_stats` and `early_loss_diag` periodically.
- Attention/Early-step integration: added differentiable fallback attention proxy wired into `AttentionEarlyStepLoss` so gradients flow in `cloaker.py`; per-step EOT draws and early loss now logged into manifest when provided.
 - Scripts shims added: `scripts/run_cloaker.sh`, `scripts/eval_gemini.sh`, `scripts/ui.sh`.
 - Metrics: added `scripts/metrics_sanity.py` and `scripts/prefetch_metrics.py`; Make targets `metrics` and `preftch-metrics`. Added `--no_id_loss` to support offline runs.
 - UI updated to new cloaker signature and defaults to offline-safe metrics.

In progress
- Option A: Wire PixArt VAE latents into LatentVarianceLoss (LA/LE); compute early-step attention mass on VAE latent tokens with differentiable proxy; blend with PixArt-derived step weights.
- Loss math completion (LA/LE details, PID/SimAC ablations). Attention/early-step integration with true surrogate signals pending (weights/sigmas, CFG desync).
- Cloaker: broaden EOT (multi-sample per step) and add optimizer restarts + early-stop; persist full draws.

Next
1) Expose PixArt true early-step weights/sigmas and (if possible) score/velocity for CFG desync; blend with proxy for gradient flow when needed.
2) Add tokenizer-based subject-token mapping; refine ring-to-token projection.
3) Expand EOT grid: samplers {DDIM, DPM++/Euler}, CFG {5,9,12}, JPEG {60,75,85,95}, resize {0.75,0.9,1.0,1.1}, crop ±6%, HSV jitter; add mask area 5–40% with dilation/erosion and inpainting path.
4) Finalize metrics: cache LPIPS/InsightFace deterministically; add CLI; verify control pairs.
5) Implement Gemini eval client (env-based auth) and caching; produce results.csv + Markdown table. Add black-box-in-the-loop optimizer (query-efficient: bandit/CEM) to optionally run with the Gemini API for white-box-style attacks via decision-only feedback.
6) UI polish: Fast/Robust presets, display metrics; smoke 3-image thresholds (LPIPS≤0.02, ID delta≥30%).
7) Robustness sweep + tuning; update defaults; write results.

* Goals & success criteria [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] Ship a single-GPU TEE-ready demo that **reduces identity recontextualization** by Nano-Banana while keeping images human-intact.
- [ ] Pass metrics: **LPIPS ≤ 0.02** (original vs cloaked), **≥ 50% identity-similarity drop** after edits vs uncloaked baseline, robust under **JPEG/resize/crop/color/inpaint**.
- [ ] Provide ablations: latent-variance head vs attention-early head; pixel vs DCT parameterization; with vs without differentiable JPEG.

* Repo scaffolding & env (uv) [diffusers](https://huggingface.co/docs/diffusers/en/index)
- [x] `uv init` project; create `pyproject.toml` with deps: diffusers, transformers, accelerate, safetensors, lpips, insightface, pillow, gradio, numpy, torch, torchvision, diff-jpeg.
- [x] `uv lock && uv sync`; verify CUDA and deterministic flags (cuDNN benchmark off) are set in `.env` or launcher. (CUDA wheels install note in Makefile.)
- [x] Add `scripts/` shims: `scripts/run_cloaker.sh`, `scripts/eval_gemini.sh`, `scripts/ui.sh` for reproducible runs.

* Data & assets [Athalye EOT](https://proceedings.mlr.press/v80/athalye18b/athalye18b.pdf)
- [ ] Place **10 consented/synthetic faces** + **5 objects** in `assets/images/`; seed masks (face bboxes) in `assets/masks/`.
- [x] Define prompts JSON for 8 edit tasks; include mask-based inpainting scenarios.

* Surrogates & hooks [PixArt-Σ](https://github.com/PixArt-alpha/PixArt-sigma) [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742)
- [x] Integrate **PixArt-Σ** via diffusers surrogate; attention hooks and probes working. (Full 1024 smoke depends on weight availability.)
- [ ] (Optional) Integrate **FLUX.1 Kontext** weights if GPU budget allows; otherwise simulate with FLUX pipeline stubs.
- [x] Implement `banana_peel/hooks.py`: register **cross/self-attention** forward hooks; expose per-layer stats; ring-sampler for **mask boundaries**.
  - [x] Add `register_attn_tensor_hooks` to capture averaged attention tensors for early layers.
  - [ ] Expose true PixArt early-step weights/sigmas and, if available, cond/uncond score/velocity; API to retrieve signals for CFG desync.

* Losses — dual-head design [LA/LE](https://openreview.net/pdf?id=Fh9XlJnXb5) [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742)
- [ ] `LatentVarianceLoss`: implement **LA/LE** objective + PID/SimAC baselines against surrogate **VAE** latents; maximize variance while constraining perceptual drift.
- [ ] `AttentionEarlyStepLoss`: weight early **steps/noise**; penalize subject-token attention; add **cond/uncond branch desync** term; mask-boundary instability term.
- [ ] Always include **InsightFace** distance as a black-box identity term; cap visual change with **LPIPS**.
  - [x] Skeleton implementations for all loss classes added.
  - [x] Wire attention maps into `AttentionEarlyStepLoss` via differentiable fallback proxy; gradients now reach the perturbation. [TODO] Add real PixArt score/velocity + CFG desync when exposed.

* Cloaker loop & parameterizations [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG) [Athalye EOT](https://proceedings.mlr.press/v80/athalye18b/athalye18b.pdf)
- [x] `banana_peel/cloaker.py`: implement δ parameterization: **pixel L∞** (ε ∈ {4/255, 6/255}) and **DCT high-freq** mask; choose per image via quick LPIPS sweep. (Selection logic TBD.)
- [x] Add **differentiable JPEG** and **resize/crop/color jitter** into the forward pass; randomize **mask shapes/areas** (5–40%). (Mask sampling + seam ring weighting done.)
- [ ] EOT grid: samplers {DDIM, DPM++}, CFG {5, 9, 12}, seeds, JPEG Q {60,75,85,95}, resize {0.75,0.9,1.0,1.1}, crop ±6%, small HSV jitter. Multi-sample EOT per step.
- [ ] Optimize with Adam/PGD hybrid; 3–5 restarts; project to norm ball each step; early stop on LPIPS threshold. Persist early-stop in manifest.
  - [x] Log per-step EOT draws in manifest; surrogate attention stats and early-step diagnostic value.

* Decision branches (architectural hedge) [PDM vs LDM](https://arxiv.org/abs/2404.13320)
- [ ] **Path A (VAE present)**: emphasize `LatentVarianceLoss` + PID/SimAC; keep EOT & DCT.
- [ ] **Path B (No VAE / robust codec)**: emphasize `AttentionEarlyStepLoss` with early-timestep weighting and branch-desync; keep mask-boundary terms.
- [ ] Train **both** jointly; select best per-image cloak by robustness sweep.

* Metrics & logging [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] `banana_peel/metrics.py`: cache LPIPS/InsightFace; expose CLI to compute (original vs cloaked) and (edited vs edited-cloaked) identity deltas.
- [ ] Log run manifest (config, seeds, model hashes, EOT draws, losses); save attention stats snapshots for QA.
  - [x] Metrics helpers implemented; CLI for (original vs cloaked) added; metrics sanity script; prefetch script.
  - [x] Pytest added; 4 tests passing (losses/hooks).

* Black-box eval harness (Nano-Banana) [Gemini API](https://ai.google.dev/gemini-api/docs/image-generation)
- [x] `banana_peel/eval_harness_gemini.py`: call **Gemini 2.5 Flash Image** with fixed 8 prompts for each image; collect edited outputs for **cloaked vs uncloaked**.
- [x] Produce CSV/Markdown table: per-task identity delta, LPIPS, and pass/fail by robustness grid.
  - [x] Mocked offline edits for dry-runs implemented.
  - [x] **Smoke test setup**: Added `justfile` with `just gemini-smoke` command for testing real Nano-Banana API; requires `GEMINI_API_KEY` or `GOOGLE_API_KEY` environment variable.

* UI & packaging [diffusers](https://huggingface.co/docs/diffusers/en/index)
- [x] `banana_peel/ui.py`: Gradio app (upload → cloak → choose edit scenario → run black-box eval → show side-by-side + metrics).
- [x] Add `README.md` quickstart; `uv run` commands; example artifacts.

* Ablations & report [LA/LE](https://openreview.net/pdf?id=Fh9XlJnXb5) [Athalye EOT](https://proceedings.mlr.press/v80/athalye18b/athalye18b.pdf)
- [ ] Ablate: no early-step loss; pixel vs DCT; no Diff-JPEG; narrow vs broad EOT; Path A vs Path B dominance.
- [ ] Summarize in `docs/results.md` with plots/tables, and callouts to failure modes.

* Risk register & fallbacks [PDM vs LDM](https://arxiv.org/abs/2404.13320)
- [ ] If FLUX weights unavailable → run PixArt-Σ only; expand EOT breadth.
- [ ] If API quota tight → cache a fixed subset of edits; include local surrogate edits for visualization only.
- [ ] If portraits show visible artifacts → drop ε to 4/255; raise perceptual weight; prefer pixel-param for faces.

* Submission checklist (hackathon) [Gemini API](https://ai.google.dev/gemini-api/docs/image-generation)
- [ ] Video: 2-minute walkthrough (before/after, metrics).
- [ ] Repo: reproducible scripts + `pyproject.toml` + `uv` instructions.
- [ ] Docs: `agents.md`, `deepreach.md`, `plan.md`, `README.md`, `docs/results.md`.

* Command quickstarts (for the agent) [diffusers](https://huggingface.co/docs/diffusers/en/index)
- [x] `scripts/run_cloaker.sh assets/images/alice.png --no_id_loss`
- [x] `uv run python -m banana_peel.metrics --orig assets/images/alice.png --cloak artifacts/alice_cloaked.png`
- [x] `uv run python -m banana_peel.eval_harness_gemini --images assets/images --prompts assets/prompts.json --out artifacts/`
- [x] `uv run python -m banana_peel.ui`
  - [x] `uv run python scripts/pixart_sanity.py`
- [x] **Justfile commands**: `just gemini-smoke` (real API test), `just sanity` (local test), `just eval-model model_name` (custom model evaluation)

* Definition of done (sign-off) [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] All success criteria met on the eval suite with logs and artifacts.
- [ ] Dual-head losses implemented and ablated; report written.
- [ ] UI demo operates end-to-end on single H200 inside TEE (attestation handled externally).
