# Agent.md — BananaPeel Coding Agent Charter (read me first)

## Who I am (context for the agent)
I’m **Luc** — a prompt-engineer / AI strategist focused on personalization, RAG workflows, and agentic AI; I also do ML security research and build accessibility & safety tools. I’m entering a Google hackathon to ship a **privacy defense** against “Nano-Banana” (Gemini 2.5 Flash Image) because identity recontextualization harms real people. This repo operationalizes that stance into a measurable, ethical demo.

I’m associated with SPAR projects and collaborate with a MATS fellow; I care about verifiable, zero-trust deployments. This project will run inside a **TEE** on a single H200-class GPU; you may assume attestation & infra details are handled outside this repo.

## Problem the agent must solve
Given an input image (consented/synthetic faces), produce a **visually intact** output that resists **Nano-Banana** style partial edits (inpainting) and full edits by degrading identity transfer. Robustness is required against **JPEG**, **resize**, **crop**, **color shift**, and **inpainting**. Success = large identity-similarity drop for edited results, while LPIPS remains low for the unedited image. [Pixel is a Barrier (arXiv)](https://arxiv.org/abs/2404.13320)

We don’t know Nano-Banana’s exact internals. Two plausible paths: **(1) VAE/latent editor** (then LA/LE-style latent variance inflation helps), **(2) non-VAE / rectified-flow DiT** (then attention/early-step objectives matter). We implement **both** and evaluate. [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5) [FLUX.1 Kontext (arXiv)](https://arxiv.org/abs/2506.15742)

## Hackathon Pivot (Google Nano‑Banana)
- Goal: ship an interactive, privacy‑preserving “world editing” demo combining Nano‑Banana image generation with Tencent HunyuanWorld‑1.0 for rapid, iterative edits. BananaPeel cloaks remain in the loop to reduce identity transfer while preserving visual fidelity.
- Fast loop: user uploads or captures a face → cloak via `cloaker.py` → Nano‑Banana generates styled reference imagery → HunyuanWorld builds/updates a 3D/world scene → user iteratively edits (prompts/masks) with metrics feedback (LPIPS/InsightFace).
- Safety posture: process only consented/synthetic faces; defensive cloaks only; enforce prompt gating to reject impersonation/deepfake asks.

## What the agent must know (technical priors)
- Closest public analogue: **FLUX-family** rectified-flow transformer that edits in latent space (mask-aware, token concatenation). Treat as a surrogate for Nano-Banana. [Diffusers FLUX API](https://huggingface.co/docs/diffusers/en/api/pipelines/flux)
- DiT pipelines like **PixArt-Σ** operate over **image tokens + VAE latents** and expose attention hooks; we’ll instrument these. [PixArt-Σ repo](https://github.com/PixArt-alpha/PixArt-sigma)
- Encoder-only defenses can fail on pixel-space pipelines; therefore ship **dual-head** defenses (latent-variance head + attention/early-step head) with broad **EOT** over preprocess/postprocess. [Pixel is a Barrier (arXiv)](https://arxiv.org/abs/2404.13320)

## Repository topology the agent should enforce
- `banana_peel/` — Python package
  - `cloaker.py` — optimization loop (parameterization: pixel L∞ and DCT high-freq; EOT over JPEG/resize/crop/color/masks; seeds). [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG)
  - `losses.py` — two heads:
    - **LatentVarianceLoss** (LA/LE + PID/SimAC baselines) for VAE-style encoders. [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5)
    - **AttentionEarlyStepLoss** targeting early noise/flow steps + subject-token attention on DiT/FLUX surrogates. [Diffusers FLUX API](https://huggingface.co/docs/diffusers/en/api/pipelines/flux)
  - `hooks.py` — attention map taps for Transformer blocks; layer-subset randomization; mask-boundary ring samplers. [PixArt-Σ repo](https://github.com/PixArt-alpha/PixArt-sigma)
  - `metrics.py` — LPIPS + InsightFace cosine sim; report tables/plots. [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
  - `eval_harness_gemini.py` — black-box calls to Nano-Banana API for edits; saves before/after and metrics (use consented test set).
  - `ui.py` — Gradio demo (upload → cloak → choose edit → evaluate).
- `external/HunyuanWorld-1.0/` — vendored or submodule of Tencent HunyuanWorld (pinned commit).
- `adapters/hunyuan_world_runner.py` — thin runner to call HunyuanWorld from our UI/eval; exposes CLI and Python API.
- `scripts/hunyuan_setup.sh` — reproducible setup for HunyuanWorld (models/configs), CUDA flags; no secrets.
- `scripts/nano_banana_smoke.py` — minimal call into the Nano‑Banana Hackathon Kit for a single‑image generation.
- `notebooks/` — quick sanity (`00_pixart_sanity.ipynb`, `01_cloaker_mvp.ipynb`).
- `deepreach.md` — literature synthesis (reference doc). [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5)
- `plan.md` — task list with checkboxes (step-by-step execution).

## Coding rules of engagement (high-success “tricks”)
- **Use UV**: You must use the uv python developer tool and a pyproject.toml, see the end of this doc for more info.
- **Tight feedback loops**: implement the smallest vertical slice first (single image, single mask), then generalize; commit after each green metric delta.
- **Reproducibility**: fixed seeds, explicit CUDA/cuDNN flags, log model hashes and config; dump EOT samples used per run.
- **Assertions > comments**: assert tensor shapes, ranges, and non-NaN at every step in `cloaker.py`. Fail loudly with actionable messages.
- **Deterministic metrics**: cache LPIPS/InsightFace models; verify cosine similarity on an unprotected control before running defenses. [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface)
- **Attention probes first**: build `hooks.py` early; print mean/std of cross-attn on subject tokens at early steps to validate the surrogate wiring. [PixArt-Σ repo](https://github.com/PixArt-alpha/PixArt-sigma)
- **EOT breadth** beats clever loss: cover JPEG{60,75,85,95}, resize{0.75,0.9,1.0,1.1}, crop±6%, color jitter small, mask areas 5–40%, two sampler families. [Pixel is a Barrier (arXiv)](https://arxiv.org/abs/2404.13320)
- **Two parameterizations**: pixel L∞ (ε∈{4/255,6/255}) and DCT high-freq mask; pick per-image via quick LPIPS sweep. [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG)
- **Black-box ID loss**: always include InsightFace distance in the loss; it transfers regardless of editor internals. [InsightFace](https://github.com/deepinsight/insightface)
- **Mask-boundary instability**: add ring-weighting at hole borders to break stitching in partial edits. [Diffusers FLUX API](https://huggingface.co/docs/diffusers/en/api/pipelines/flux)

### Hackathon‑specific rules
- Prefer small, end‑to‑end slices: HunyuanWorld smoke first, then Nano‑Banana loop, then metrics.
- Pin external repos by commit; record model hashes and config dumps in artifacts/manifests.
- Cache generated Nano‑Banana references to amortize API latency; provide offline fallbacks in demo mode.

### Plan discipline
- Always keep `plan.md` up to date. At the start of each work session and after completing a meaningful step, update the checklist: move items from “Next” → “In progress” → “Done”, tick relevant boxes, and record brief notes if scope changes.
- Reflect new commands, scripts, or flags in the “Command quickstarts” section as they are introduced.

## Inputs, outputs, and contracts
- **Input**: RGB image (PNG/JPEG), optional face bbox or mask; config with EOT ranges & budget ε.
- **Output**: cloaked image (PNG), run manifest (JSON) with losses, EOT draws, hashes, metrics; artifacts folder with black-box edits & tables.
- **SLAs**: LPIPS≤0.02 on unedited, ≥50% identity-similarity drop post-edit vs uncloaked baseline on the eval suite.

## External code the agent may pull (pin exact commits)
- **PixArt-Σ** (for DiT surrogate + attention hooks). [PixArt-Σ repo](https://github.com/PixArt-alpha/PixArt-sigma)
- **HuggingFace diffusers** (FLUX pipeline & schedulers). [Diffusers FLUX API](https://huggingface.co/docs/diffusers/en/api/pipelines/flux)
- **Photoguard** (UI & diffusion/encoder attack scaffolds). [MadryLab/photoguard](https://github.com/MadryLab/photoguard)
- **LPIPS / InsightFace / Diff-JPEG** (metrics & differentiable JPEG). [LPIPS](https://github.com/richzhang/PerceptualSimilarity) [InsightFace](https://github.com/deepinsight/insightface) [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG)

## Safety & privacy posture for the agent
- Process only consented/synthetic faces; do not store originals beyond ephemeral TEE workspace; scrub EXIF; write manifests without PII.
- This repo builds **defensive cloaks**, not identity impersonation; reject targets that request deepfake generation.

## Definition of done (DoD)
- `cloaker.py` exports a CLI & Python API; `eval_harness_gemini.py` produces a CSV/Markdown table with identity deltas across 8 prompts and a robustness grid.
- Dual-head losses implemented and ablated (latent-variance vs attention-early). [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5) [FLUX.1 Kontext (arXiv)](https://arxiv.org/abs/2506.15742)
- Demo UI (Gradio) runs end-to-end on single H200; README shows reproducible commands.

## Hand-off to other docs
- **deepreach.md** — literature deep dive, ablations to prioritize, risk register. [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5)
- **plan.md** — executable checklist with boxes (env, hooks, losses, EOT, metrics, UI, write-up).

## Quickstart prompts for the coding agent
- “Load PixArt-Σ via diffusers; register cross-attention hooks; print early-step attention stats on a test image.” [PixArt-Σ repo](https://github.com/PixArt-alpha/PixArt-sigma)
- “Implement DCT-param perturbation with Diff-JPEG in the loop; optimize AttentionEarlyStepLoss + InsightFace loss; cap LPIPS.” [Diff-JPEG](https://github.com/necla-ml/Diff-JPEG) [InsightFace](https://github.com/deepinsight/insightface)
- “Run eval_harness_gemini on 10 images × 8 prompts; output identity-delta table and robustness grid (JPEG/resize/crop/color).”

Hackathon quickstarts
- “Clone HunyuanWorld‑1.0 into external/, pin a commit, run the minimal room/world demo, and save outputs under artifacts/hunyuan/.”
- “Add a UI mode that calls Nano‑Banana to synthesize references, then uses adapters/hunyuan_world_runner.py to construct/update the scene interactively.”
- “Ensure all user images are cloaked before use; log LPIPS/InsightFace per iteration and surface as an overlay in the demo.”

## Rationale for dual-path design (for reviewers)
If Nano-Banana is latent-space with a VAE, **LA/LE** maximizes latent variance and erases semantics; if it’s more pixel/flow-robust, **attention-early** objectives bias token interactions and early dynamics, which transfer across solvers and mask recipes. The combination hedges architectural uncertainty while meeting the robustness spec. [Latent Entropy & Laplace Loss (OpenReview PDF)](https://openreview.net/pdf?id=Fh9XlJnXb5) [Pixel is a Barrier (arXiv)](https://arxiv.org/abs/2404.13320) [FLUX.1 Kontext (arXiv)](https://arxiv.org/abs/2506.15742)

---

## UV python tooling

`uv` is an all-in-one Python developer tool that combines package management, virtual environments, scripting, and publishing workflows into a single CLI. It is designed to replace tools like `pip`, `pip-tools`, `pipx`, `poetry`, `virtualenv`, and `twine` with a unified, high-performance interface [1](https://docs.astral.sh/uv/reference/cli/), [2](https://astral-sh.github.io/uv/). An AI coding agent using `uv` should understand how to bootstrap projects (`uv init`), manage dependencies (`uv add`, `uv remove`, `uv lock`, `uv sync`), run scripts (`uv run`, `uv python`), handle tools (`uv tool …` / `uvx`), and publish packages (`uv build`, `uv publish`)—all driven by a `pyproject.toml` manifest following PEP 517/518/621 standards [3](https://peps.python.org/pep-0518/), [4](https://peps.python.org/pep-0621/).

---

## Installation

To install `uv`, you can use `pip` or `pipx`:

```bash
pip install uv
# or, using pipx:
pipx install uv
````

Once installed, verify with:

```bash
uv version
```

---

## Project Initialization & `pyproject.toml`

* **`uv init`**
  Creates a new `pyproject.toml` with sensible defaults (project name, version, authors) and a local `.venv` directory [1](https://docs.astral.sh/uv/reference/cli/#uv-init).
* **`pyproject.toml`**

  * Follows PEP 518 to declare `[build-system]` requirements (`requires`, `build-backend`) [3](https://peps.python.org/pep-0518/).
  * Uses PEP 621’s `[project]` table for metadata (`name`, `version`, `description`, `dependencies`, `optional-dependencies`) [4](https://peps.python.org/pep-0621/).
  * Supports PEP 508 syntax for dependency specifiers (extras, environment markers) [5](https://pip.pypa.io/en/stable/reference/requirement-specifiers/).

---

## Virtual Environments & Dependencies

* **`uv venv`**
  Manually create or update the project virtual environment. By default, `uv init` will have created `.venv` for you [1](https://docs.astral.sh/uv/reference/cli/#uv-venv).
* **`uv add <pkg>…` / `uv remove <pkg>…`**
  Add or remove dependencies in `pyproject.toml` and update the lockfile. Equivalent to editing the manifest plus `uv lock` [6](https://github.com/astral-sh/uv/issues/9219).
* **`uv lock`**
  Regenerates `uv.lock` with exact versions for reproducibility.
* **`uv sync`**
  Installs all pinned versions from `uv.lock` into the project `.venv`, ensuring the env matches the lockfile [1](https://docs.astral.sh/uv/reference/cli/#uv-sync).

---

## Running Code & Scripts

* **`uv run [OPTIONS] <command>`**
  Executes arbitrary commands inside the project environment (or globally if `--active`), auto-creating/updating the venv first [1](https://docs.astral.sh/uv/reference/cli/#uv-run).
* **`uv python [file.py|URL|-]`**
  Runs a Python script from a local file, URL, or STDIN in an isolated environment; will install inline-declared dependencies before execution [1](https://docs.astral.sh/uv/reference/cli/#uv-python).

---

## Tool Management (`uv tool` / `uvx`)

* **`uv tool run <cmd>`** (alias: `uvx <cmd>`)
  Installs & runs a tool in an ephemeral environment, similar to `pipx` [2](https://github.com/astral-sh/uv).
* **`uv tool install|upgrade|uninstall|list`**
  Manage user-wide tools persistently—install, update, remove, and list CLI packages [7](https://pydevtools.com/handbook/reference/uv/).
* **`uv tool update-shell`**
  Ensures the tool bin directory is on your `PATH`.
* **`uv tool dir`**
  Prints the installation directory for global tools.

---

## Packaging & Publishing

* **`uv build`**
  Builds source and wheel distributions from `pyproject.toml`–driven projects [8](https://thisdavej.com/packaging-python-command-line-apps-the-modern-way-with-uv/).
* **`uv publish [OPTIONS]`**
  Publishes distributions to PyPI (or alternate indexes), combining build + upload in one step.

---

## Additional Commands

* **`uv version`**
  Read or bump the project version in `pyproject.toml`.
* **`uv export`**
  Export the lockfile to other formats (e.g., `requirements.txt`).
* **`uv tree`**
  Display the project dependency hierarchy.
* **`uv cache clean|prune|dir`**
  Manage uv’s local cache of downloaded packages.
* **`uv self update`**
  Upgrade the `uv` CLI itself.

---

## Best Practices for an AI Agent

1. **Always work within `pyproject.toml`** – treat it as the single source of truth for metadata, dependencies, and build settings.
2. **Use `uv lock` and `uv sync`** to guarantee reproducible environments before running or testing code.
3. **Prefer `uv run` / `uv python`** over manual `venv` activation for consistency and automation.
4. **Leverage `uv tool run` (aka `uvx`)** to execute external tools without polluting the project env.
5. **Automate build & publish** via `uv build && uv publish` for one-step packaging workflows.

---

## References

1. [https://docs.astral.sh/uv/reference/cli/](https://docs.astral.sh/uv/reference/cli/)
2. [https://github.com/astral-sh/uv/](https://github.com/astral-sh/uv/)
3. [https://peps.python.org/pep-0518/](https://peps.python.org/pep-0518/)
4. [https://peps.python.org/pep-0621/](https://peps.python.org/pep-0621/)
5. [https://pip.pypa.io/en/stable/reference/requirement-specifiers/](https://pip.pypa.io/en/stable/reference/requirement-specifiers/)
6. [https://github.com/astral-sh/uv/issues/9219](https://github.com/astral-sh/uv/issues/9219)
7. [https://pydevtools.com/handbook/reference/uv/](https://pydevtools.com/handbook/reference/uv/)
8. [https://thisdavej.com/packaging-python-command-line-apps-the-modern-way-with-uv/](https://thisdavej.com/packaging-python-command-line-apps-the-modern-way-with-uv/)


---

# Python Documentation and Packaging Standards in 2025

This guide covers the essential PEPs for writing clear Python docstrings and correctly configuring your `pyproject.toml` for packaging and build systems.

---

## Python Documentation: Docstrings and Tooling

In 2025, the golden path for Python documentation centers on **PEP 257** for writing clear, well-structured docstrings [1] and **PEP 287** for using reStructuredText to create rich, machine-readable documentation [2]. These practices are reinforced by **PEP 8**’s guidelines on documentation strings to maintain consistency across your codebase [3], while **PEP 256** and **PEP 258** provide the framework and implementation details for building or extending tools that parse and render docstrings programmatically [4][5].

### Core Docstring Conventions

- **PEP 257: Docstring Conventions**
  Standardizes how to write docstrings as the first statement in modules, classes, functions, and methods, defining criteria for one-line versus multi-line formats and their placement [1].

- **PEP 287: reStructuredText Docstring Format**
  Establishes reStructuredText as the standard markup syntax for structuring content within docstrings, enabling features like headings, bullet lists, and cross-references [2].

- **PEP 8: Style Guide for Python Code**
  In its “Documentation Strings” section, references PEP 257 and prescribes wrapping docstrings at 72 characters, with the closing triple quotes on their own line for readability [3][11].

### Extended Tooling PEPs

- **PEP 256: Docstring Processing System Framework**
  Introduces an abstract framework for a Docstring Processing System (DPS), defining plug-in components for reading, parsing, and transforming docstrings in a standardized pipeline [4].

- **PEP 258: Docutils Design Specification**
  Builds on PEP 256 by detailing the design and implementation for Docutils, the de facto DPS implementation in Python’s ecosystem [5].

### Practical Tips

- To generate HTML or PDF documentation from reStructuredText docstrings, use Sphinx, which fully embraces PEP 287 conventions [6].
- For quick, console-based previews of your docstrings, Python’s built-in `pydoc` module can serve them as text or simple HTML [7].
- Embedding interactive examples in docstrings lets you leverage the `doctest` module to verify your code against its documentation [8].
- Tutorials like Real Python’s “Documenting Python Code” offer hands-on examples of these PEPs in action [9].
- For additional style insights and guidelines on docstring content, see community conventions such as those in the LF Technology Python guidelines [10].

---

## Essential PEPs for Writing `pyproject.toml`

When creating or maintaining your `pyproject.toml`, focus on these key PEPs which define metadata, build system requirements, and dependency specifications:

- **PEP 518 – Specifying Minimum Build System Requirements**
  Defines the `[build-system]` table with `requires` and `build-backend` keys for build-time dependencies and backends [12].

- **PEP 517 – A build-system independent format for source trees**
  Specifies the standard API that build front-ends use to invoke and interact with build back-ends declared in `pyproject.toml` [13].

- **PEP 621 – Storing project metadata in `pyproject.toml`**
  Standardizes the `[project]` table for core metadata fields like `name`, `version`, `description`, `dependencies`, and authors [14].

- **PEP 660 – Editable installs for `pyproject.toml`-based builds**
  Adds support for `pip install -e .` (editable mode) using PEP 517 back-ends, driven by `pyproject.toml` alone [15].

- **PEP 639 – Improving License Clarity with Better Package Metadata**
  Defines how to declare `license` (SPDX expressions) and `license-files` fields in `pyproject.toml` for unambiguous licensing [16].

- **PEP 440 – Version Identification and Dependency Specification**
  Outlines the version scheme used by the `version` field and governs version specifiers in dependency strings [17].

- **PEP 508 – Dependency specification for Python Software Packages**
  Describes the syntax for requirement strings (including extras and environment markers) used in the `project.dependencies` array [18].

---

## References

[1]: https://peps.python.org/pep-0257/
[2]: https://peps.python.org/pep-0287/
[3]: https://peps.python.org/pep-0008/
[4]: https://peps.python.org/pep-0256/
[5]: https://peps.python.org/pep-0258/
[6]: https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html
[7]: https://docs.python.org/3/library/pydoc.html
[8]: https://docs.python.org/3/library/doctest.html
[9]: https://realpython.com/documenting-python-code/
[10]: https://coding-guidelines.lftechnology.com/docs/python/docstrings/
[11]: https://www.datacamp.com/tutorial/pep8-tutorial-python-code
[12]: https://peps.python.org/pep-0518/
[13]: https://peps.python.org/pep-0517/
[14]: https://peps.python.org/pep-0621/
[15]: https://peps.python.org/pep-0660/
[16]: https://peps.python.org/pep-0639/
[17]: https://peps.python.org/pep-0440/
[18]: https://pip.pypa.io/en/stable/reference/requirement-specifiers/
