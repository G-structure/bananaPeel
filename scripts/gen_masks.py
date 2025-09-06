from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def gen_ellipse_mask(w: int, h: int, scale: float = 0.6) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = w // 2, h // 2
    rx, ry = int(w * scale / 2), int(h * scale / 2)
    box = (cx - rx, cy - ry, cx + rx, cy + ry)
    draw.ellipse(box, fill=255)
    return mask


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="assets/images", help="input images dir")
    ap.add_argument("--out", default="assets/masks", help="output masks dir")
    args = ap.parse_args()

    in_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = list(in_dir.glob("*.jpg")) + list(in_dir.glob("*.png"))
    for p in imgs:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        m = gen_ellipse_mask(w, h, scale=0.6)
        m.save(out_dir / (p.stem + "_mask.png"))
        print(f"Wrote {out_dir / (p.stem + '_mask.png')}")


if __name__ == "__main__":
    main()

