# BananaPeel — Privacy Cloak against Nano-Banana (Gemini 2.5 Flash Image)

Dual-head defense that degrades identity transfer for partial and full edits while keeping the original image visually intact. Implements:
- Latent-variance head (LA/LE + PID/SimAC) for VAE-style encoders
- Attention/early-step head for DiT/rectified-flow editors
- EOT over JPEG/resize/crop/color/masks

## Quickstart (uv)

1) Create env with CUDA 12.1 wheels and freeze:

```
make venv
```

2) Sanity check hooks and seam ring (saves artifacts/):

```
make sanity
```

3) Cloak an image:

```
make cloak IMG=assets/images/alice.png
```

4) Run black-box eval (mocked offline):

```
make eval
```

5) Launch UI:

```
make ui
```

## CLI

```
uv run python -m banana_peel.cloaker --in x.png --out x_cloaked.png --mode dct --profile robust --eps 0.0235
```

## Notes
- Dependencies load lazily; heavy models (LPIPS/InsightFace) initialize on first use.
- If Gemini API is unavailable, `eval_harness_gemini.py` uses a deterministic mock edit.
- Reproducibility: fixed seeds, deterministic cuDNN, manifests saved in artifacts/ by callers.

Refer to AGENTS.md, deepreach.md, and plan.md for rationale, EOT grids, and acceptance tests.

