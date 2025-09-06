# Update — Sept 2025: Split BananaPeel and HunyuanWorld Demos

Author: Luc (hackathon pivot note). This document captures the current thinking and the concrete next steps for the coding agent.

## Context
- Our goal is a privacy defense (BananaPeel cloaks) that measurably reduces identity transfer while preserving visual fidelity.
- We added a HunyuanWorld world-building demo to showcase iterative edits and scene construction with Nano‑Banana references in the loop.
- Wiring the BananaPeel UI directly into the HunyuanWorld demo created tight coupling, heavier dependencies, and confusing UX boundaries.

## Decision
- Separate concerns. Ship two independent demos:
  1) BananaPeel Cloaker (defensive-only, metrics-first, no world-gen deps)
  2) HunyuanWorld World Demo (scene building; can optionally accept a previously cloaked image but does not import cloaker)
- Keep a thin, explicit interface between them: files on disk (PNG in/artifacts out) rather than in-process calls.

## Why separation
- Security posture: defensive tooling must be operable and auditable in isolation.
- Reliability: world-gen has heavy optional deps; cloaker must stay lightweight and reproducible.
- UX clarity: users choose to cloak first (recommended) or proceed without; the world demo remains a standalone experience.
- Build hygiene: optional extras and caching are simpler when apps don’t import each other.

## What the agent should do next
1) Split the UIs
   - Keep `banana_peel/ui.py` focused on cloaking + metrics only (remove Hunyuan/Nano‑Banana wiring).
   - Add a new world UI module at `webui/world_ui.py` that drives HunyuanWorld generation (mock or full), without importing BananaPeel.
   - Provide launchers:
     - `scripts/ui.sh` → cloaker UI (unchanged, but verify it does not pull world deps).
     - `scripts/world_ui.sh` → world UI (new; starts the Hunyuan demo separately).

2) Untangle imports
   - Remove cross-imports from `banana_peel/ui.py` to `adapters/hunyuan_world_runner.py` and `scripts/nano_banana_smoke.py`.
   - Keep `adapters/hunyuan_world_runner.py` self-contained; the world UI imports it.
   - Keep `scripts/nano_banana_smoke.py` as a standalone utility used by the world UI (mock or real API).

3) Optional-deps cleanup
   - Ensure `pyproject.toml` has clear extras:
     - `hunyuan` for world demo (open3d/trimesh + vendor repo).
     - `nano` for Google GenAI client.
     - `webui` as needed for FastAPI/Uvicorn if we add a service mode.
   - The base BananaPeel install should not require world/nano extras.

4) Commands & docs
   - Update `start.md` with two clear quickstarts:
     - Cloaker UI: `uv run python -m banana_peel.ui` (or `--mode cloak` if retained).
     - World UI: `uv run python webui/world_ui.py` (mock by default; full setup via `scripts/hunyuan_setup.sh`).
   - Add a short “Use cloaker first” note in the world UI (guidance, not enforcement).

5) Artifacts & manifests
   - Maintain separate artifact roots:
     - Cloaker: `artifacts/cloaks/…` with manifest including EOT draws and metrics.
     - World: `artifacts/hunyuan/…` with panorama/world assets + manifest.

6) Tests/validation (lightweight)
   - Cloaker: keep `scripts/metrics_sanity.py` / quick LPIPS-identity check against a control.
   - World: add a trivial mock-mode smoke run that writes expected files to `artifacts/hunyuan/smoke_…`.

## Minimal implementation plan (agent TODOs)
- [ ] Create `webui/world_ui.py` with the existing world blocks from `banana_peel/ui.py` (mock toggles preserved) and no BananaPeel imports.
- [ ] Trim `banana_peel/ui.py` back to the cloaker-only interface (buttons: cloak, eval; metrics panel stays).
- [ ] Add `scripts/world_ui.sh` to launch the new world UI.
- [ ] Verify `adapters/hunyuan_world_runner.py` remains importable without side effects when Hunyuan is missing (graceful error + mock path).
- [ ] Adjust `pyproject.toml` extras: move world/nano deps under extras; keep base lean.
- [ ] Update `start.md` and `plan.md` to reflect the split and new commands.

## Interfaces (file-level contracts)
- Cloaker output: PNG + JSON manifest
  - Input: `assets/images/<name>.png` or user-uploaded file
  - Output: `artifacts/cloaks/<run_id>/image.png` and `manifest.json`
- World input: PNG reference (arbitrary)
  - Input: `artifacts/cloaks/<run_id>/image.png` (recommended) or any user image
  - Output: `artifacts/hunyuan/<scene_id>/` with `panorama.png`, `generation_manifest.json`, and world assets

## Risks and mitigations
- Duplicate UI elements across two apps → accept for clarity; share small helpers only if zero coupling.
- Users skip cloaking → world UI will display a reminder banner and optional “select cloaked image” picker.
- Heavy deps resolution in constrained envs → keep mock mode default; gate full setup behind `scripts/hunyuan_setup.sh`.

## Quick commands (post-split, target state)
- Cloaker UI
  - `uv run python -m banana_peel.ui`
- World UI (mock)
  - `uv run python webui/world_ui.py`
- World UI (full)
  - `./scripts/hunyuan_setup.sh`
  - `uv run python webui/world_ui.py`

## Definition of done for this split
- Two independent UIs launch without importing each other.
- Base install runs cloaker without hunyuan/nano extras.
- World demo runs in mock mode by default; full setup documented and gated.
- `start.md` and `plan.md` reflect the new flow; commands verified locally.

---
This separation keeps the privacy defense crisp and auditable while preserving a compelling world‑editing demo path. The world app can still consume a cloaked image, but the coupling is via files by design.

