from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List

from PIL import Image

from .metrics import identity_cosine, lpips_score


def _load_prompts(path: str) -> List[str]:
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "prompts" in obj:
        return obj["prompts"]
    if isinstance(obj, list):
        return obj
    raise ValueError("Invalid prompts.json format")


def _mock_edit(img: Image.Image, prompt: str) -> Image.Image:
    # Offline fallback: small color shift to simulate an edit
    import numpy as np

    arr = np.array(img).astype("float32")
    shift = (hash(prompt) % 11 - 5) / 255.0
    arr = arr * (1.0 + shift)
    arr = arr.clip(0, 255).astype("uint8")
    return Image.fromarray(arr)


def _try_google_genai_edit(img: Image.Image, prompt: str, model: str) -> Image.Image | None:
    """Try editing/generating an image via google-genai (Gemini) Images API.

    Returns a PIL.Image if successful, else None.
    """
    import io
    import os
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        # Prefer the new google-genai client
        import google_genai as genai  # type: ignore

        client = genai.Client(api_key=api_key)
        # Use images.generate if available
        try:
            # Synthesize an edit by conditioning on text; true inpaint requires a mask.
            res = client.images.generate(model=model, prompt=prompt)
            if hasattr(res, "images") and res.images:
                data = res.images[0].data
                return Image.open(io.BytesIO(data))
        except Exception:
            pass

        # Try edits endpoint if present (requires a mask); fallback to prompt-only
        try:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            res = client.images.edits(model=model, image=buf.getvalue(), prompt=prompt)
            if hasattr(res, "images") and res.images:
                data = res.images[0].data
                return Image.open(io.BytesIO(data))
        except Exception:
            pass
    except Exception:
        # Fallback to legacy client
        try:
            import google.generativeai as genai  # type: ignore

            genai.configure(api_key=api_key)
            m = genai.GenerativeModel(model)
            # Some SDKs expose generate_image; else use content responses
            try:
                r = m.generate_image(prompt=prompt)
                if r and hasattr(r, "image"):
                    return Image.open(io.BytesIO(r.image))
            except Exception:
                pass
        except Exception:
            return None
    return None


def run_eval_suite(images_dir: str, out_dir: str, prompts_json: str, model: str = "imagen-3.0-generate") -> str:
    """Run black-box edits and compute identity deltas vs uncloaked baselines.

    If the Gemini API is unavailable, uses a mocked edit function to allow
    local dry-runs. Auth via env (no keys are stored here).
    """
    prompts = _load_prompts(prompts_json)
    images = list(Path(images_dir).glob("*.png")) + list(Path(images_dir).glob("*.jpg"))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    for img_path in images:
        base = Image.open(img_path).convert("RGB")
        cloaked_path = Path(out_dir) / (img_path.stem + "_cloaked.png")
        if not cloaked_path.exists():
            # expect the cloaked image has been generated separately
            continue
        cloaked = Image.open(cloaked_path).convert("RGB")

        # Compute LPIPS on unedited path (placeholder here without models)
        try:
            import torch

            def to_t(x):
                import numpy as np

                t = torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0
                return t[None]

            lp_unchanged = lpips_score(to_t(base), to_t(cloaked))
        except Exception:
            lp_unchanged = float("nan")

        for p in prompts:
            # Try real Google Images API; fallback to mock if unavailable
            real_uncloaked = _try_google_genai_edit(base, p, model)
            real_cloaked = _try_google_genai_edit(cloaked, p, model)
            edited_uncloaked = real_uncloaked or _mock_edit(base, p)
            edited_cloaked = real_cloaked or _mock_edit(cloaked, p)

            try:
                import torch
                import numpy as np

                def to_t(x):
                    t = torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0
                    return t[None]

                id_un = identity_cosine(to_t(base), to_t(edited_uncloaked))
                id_cl = identity_cosine(to_t(base), to_t(edited_cloaked))
            except Exception:
                id_un = float("nan")
                id_cl = float("nan")

            rows.append({
                "image": img_path.name,
                "prompt": p,
                "lpips_unedited": lp_unchanged,
                "id_cos_uncloaked": id_un,
                "id_cos_cloaked": id_cl,
                "delta": (id_un - id_cl) if (not (isinstance(id_un, float) and math.isnan(id_un) or isinstance(id_cl, float) and math.isnan(id_cl))) else "nan",
            })

    out_csv = str(Path(out_dir) / "results.csv")
    from .metrics import write_results_table

    write_results_table(out_csv, rows)
    return out_csv


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="gemini-2.5-flash-image-preview")
    args = ap.parse_args()
    path = run_eval_suite(args.images, args.out, args.prompts, model=args.model)
    print(f"Wrote {path}")
