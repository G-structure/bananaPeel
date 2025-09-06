from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def _try_import_diffjpeg():
    try:
        from DiffJPEG.DiffJPEG import DiffJPEG  # type: ignore

        return DiffJPEG
    except Exception:
        return None


def jpeg_diff(img: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """Differentiable JPEG compression; falls back to identity if unavailable.

    Args:
        img: (B,3,H,W) float in [0,1].
        quality: JPEG quality [1,100].
    """
    DiffJPEG = _try_import_diffjpeg()
    if DiffJPEG is None:
        return img
    B, C, H, W = img.shape
    mod = DiffJPEG(height=H, width=W, differentiable=True, quality=quality)
    return mod(img)


def resize_diff(img: torch.Tensor, scale: float = 1.0, mode: str = "bilinear") -> torch.Tensor:
    """Simple differentiable resize using torch interpolate."""
    assert img.ndim == 4
    B, C, H, W = img.shape
    new_h = max(1, int(round(H * scale)))
    new_w = max(1, int(round(W * scale)))
    return F.interpolate(img, size=(new_h, new_w), mode=mode, align_corners=False if mode in {"bilinear", "bicubic"} else None)

