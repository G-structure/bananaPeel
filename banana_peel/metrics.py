from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


_LPIPS = None
_FACE = None


def init_metrics():
    """Initialize and cache LPIPS and InsightFace analyzers.

    Returns (lpips_model, face_analyzer)
    """
    global _LPIPS, _FACE
    if _LPIPS is None:
        import lpips  # type: ignore

        _LPIPS = lpips.LPIPS(net="vgg")
        _LPIPS.eval()
    if _FACE is None:
        from insightface.app import FaceAnalysis  # type: ignore

        _FACE = FaceAnalysis(name="buffalo_l")
        _FACE.prepare(ctx_id=0 if torch.cuda.is_available() else -1)
    return _LPIPS, _FACE


def lpips_score(a: torch.Tensor, b: torch.Tensor) -> float:
    lp, _ = init_metrics()
    a = a.clamp(0, 1) * 2 - 1
    b = b.clamp(0, 1) * 2 - 1
    with torch.no_grad():
        v = lp(a, b).mean().item()
    return float(v)


def identity_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    _, face = init_metrics()
    import numpy as np

    def emb(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0, 1)
        x_np = (x.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).astype("uint8")
        embs = []
        for img in x_np:
            faces = face.get(img)
            if len(faces) == 0:
                embs.append(torch.zeros(512))
            else:
                embs.append(torch.from_numpy(faces[0].normed_embedding))
        return torch.stack(embs, dim=0)

    e0 = emb(a)
    e1 = emb(b)
    e0 = torch.nn.functional.normalize(e0, dim=-1)
    e1 = torch.nn.functional.normalize(e1, dim=-1)
    cos = (e0 * e1).sum(dim=-1).mean().item()
    return float(cos)


def write_results_table(csv_path: str, rows: List[Dict[str, Any]]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def markdown_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return ""
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    from PIL import Image
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--cloak", required=True)
    args = ap.parse_args()

    def to_t(p):
        im = Image.open(p).convert("RGB")
        arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        return arr[None]

    a = to_t(args.orig)
    b = to_t(args.cloak)
    print("LPIPS:", lpips_score(a, b))
    print("Identity cosine:", identity_cosine(a, b))
