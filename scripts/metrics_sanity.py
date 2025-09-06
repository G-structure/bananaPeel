from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from banana_peel.metrics import lpips_score, identity_cosine


def to_t(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    return arr[None]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="image path to self-compare")
    args = ap.parse_args()

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    x = to_t(args.img)
    lp = lpips_score(x, x)
    cos = identity_cosine(x, x)
    print(f"LPIPS(self,self) = {lp:.6f} (should be ~0)")
    print(f"Identity cosine(self,self) = {cos:.6f} (should be close to 1)")


if __name__ == "__main__":
    main()

