# plan.md — BananaPeel execution plan (checklist for the coding agent) [diffusers](https://huggingface.co/docs/diffusers/en/index)

* Goals & success criteria [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] Ship a single-GPU TEE-ready demo that **reduces identity recontextualization** by Nano-Banana while keeping images human-intact.
- [ ] Pass metrics: **LPIPS ≤ 0.02** (original vs cloaked), **≥ 50% identity-similarity drop** after edits vs uncloaked baseline, robust under **JPEG/resize/crop/color/inpaint**.
- [ ] Provide ablations: latent-variance head vs attention-early head; pixel vs DCT parameterization; with vs without differentiable JPEG.

* Repo scaffolding & env (uv) [diffusers](https://huggingface.co/docs/diffusers/en/index)
- [ ] `uv init` project; create `pyproject.toml` with deps: diffusers, transformers, accelerate, safetensors, lpips, insightface, pillow, gradio, numpy, torch, torchvision, diff-jpeg.
- [ ] `uv lock && uv sync`; verify CUDA and deterministic flags (cuDNN benchmark off) are set in `.env` or launcher.
- [ ] Add `scripts/` shims: `scripts/run_cloaker.sh`, `scripts/eval_gemini.sh`, `scripts/ui.sh` for reproducible runs.

* Data & assets [Athalye EOT](https://proceedings.mlr.press/v80/athalye18b/athalye18b.pdf)
- [ ] Place **10 consented/synthetic faces** + **5 objects** in `assets/images/`; seed masks (face bboxes) in `assets/masks/`.
- [ ] Define prompts JSON for 8 edit tasks; include mask-based inpainting scenarios.

* Surrogates & hooks [PixArt-Σ](https://github.com/PixArt-alpha/PixArt-sigma) [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742)
- [ ] Integrate **PixArt-Σ** via diffusers; smoke-test generation at 1024.
- [ ] (Optional) Integrate **FLUX.1 Kontext** weights if GPU budget allows; otherwise simulate with FLUX pipeline stubs.
- [ ] Implement `banana_peel/hooks.py`: register **cross/self-attention** forward hooks; expose per-layer stats; ring-sampler for **mask boundaries**.

* Losses — dual-head design [LA/LE](https://openreview.net/pdf?id=Fh9XlJnXb5) [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742)
- [ ] `LatentVarianceLoss`: implement **LA/LE** objective + PID/SimAC baselines against surrogate **VAE** latents; maximize variance while constraining perceptual drift.
- [ ] `AttentionEarlyStepLoss`: weight early **steps/noise**; penalize subject-token attention; add **cond/uncond branch desync** term; mask-boundary instability term.
- [ ] Always include **InsightFace** distance as a black-box identity term; cap visual change with **LPIPS**.

* Cloaker loop & parameterizations [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG) [Athalye EOT](https://proceedings.mlr.press/v80/athalye18b/athalye18b.pdf)
- [ ] `banana_peel/cloaker.py`: implement δ parameterization: **pixel L∞** (ε ∈ {4/255, 6/255}) and **DCT high-freq** mask; choose per image via quick LPIPS sweep.
- [ ] Add **differentiable JPEG** and **resize/crop/color jitter** into the forward pass; randomize **mask shapes/areas** (5–40%).
- [ ] EOT grid: samplers {DDIM, DPM++}, CFG {5, 9, 12}, seeds, JPEG Q {60,75,85,95}, resize {0.75,0.9,1.0,1.1}, crop ±6%, small HSV jitter.
- [ ] Optimize with Adam/PGD hybrid; 3–5 restarts; project to norm ball each step; early stop on LPIPS threshold.

* Decision branches (architectural hedge) [PDM vs LDM](https://arxiv.org/abs/2404.13320)
- [ ] **Path A (VAE present)**: emphasize `LatentVarianceLoss` + PID/SimAC; keep EOT & DCT.
- [ ] **Path B (No VAE / robust codec)**: emphasize `AttentionEarlyStepLoss` with early-timestep weighting and branch-desync; keep mask-boundary terms.
- [ ] Train **both** jointly; select best per-image cloak by robustness sweep.

* Metrics & logging [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] `banana_peel/metrics.py`: cache LPIPS/InsightFace; expose CLI to compute (original vs cloaked) and (edited vs edited-cloaked) identity deltas.
- [ ] Log run manifest (config, seeds, model hashes, EOT draws, losses); save attention stats snapshots for QA.

* Black-box eval harness (Nano-Banana) [Gemini API](https://ai.google.dev/gemini-api/docs/image-generation)
- [ ] `banana_peel/eval_harness_gemini.py`: call **Gemini 2.5 Flash Image** with fixed 8 prompts for each image; collect edited outputs for **cloaked vs uncloaked**.
- [ ] Produce CSV/Markdown table: per-task identity delta, LPIPS, and pass/fail by robustness grid.

* UI & packaging [diffusers](https://huggingface.co/docs/diffusers/en/index)
- [ ] `banana_peel/ui.py`: Gradio app (upload → cloak → choose edit scenario → run black-box eval → show side-by-side + metrics).
- [ ] Add `README.md` quickstart; `uv run` commands; example artifacts.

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
- [ ] `uv run python -m banana_peel.cloaker --in assets/images/alice.png --out out/alice_cloaked.png --param dct --eps 0.0235`
- [ ] `uv run python -m banana_peel.metrics --orig assets/images/alice.png --cloak out/alice_cloaked.png`
- [ ] `uv run python -m banana_peel.eval_harness_gemini --images assets/images --cloaked out/ --prompts assets/prompts.json --out artifacts/`
- [ ] `uv run python -m banana_peel.ui`

* Definition of done (sign-off) [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- [ ] All success criteria met on the eval suite with logs and artifacts.
- [ ] Dual-head losses implemented and ablated; report written.
- [ ] UI demo operates end-to-end on single H200 inside TEE (attestation handled externally).
