from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .diffjpeg_wrap import jpeg_diff, resize_diff
from .losses import AttentionEarlyStepLoss, IdentityPreserveLoss, JPEGConsistencyLoss, LatentVarianceLoss
from .hooks import compute_seam_ring
from .surrogates import DiffusersSurrogate


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img.convert("RGB"))
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return t


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    t = t.clamp(0, 1).detach().cpu()
    arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def _project_linf(x: torch.Tensor, x0: torch.Tensor, eps: float) -> torch.Tensor:
    return (x0 - eps).clamp(0, 1).max((x0 + eps).clamp(0, 1).min(x))


def _dct2(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.dct(torch.fft.dct(x, norm="ortho", dim=-1), norm="ortho", dim=-2)


def _idct2(X: torch.Tensor) -> torch.Tensor:
    return torch.fft.idct(torch.fft.idct(X, norm="ortho", dim=-1), norm="ortho", dim=-2)


def _high_freq_mask(h: int, w: int, frac: float = 0.25) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    r = torch.sqrt(((yy - h / 2) / (h / 2 + 1e-6)) ** 2 + ((xx - w / 2) / (w / 2 + 1e-6)) ** 2)
    # mask out low frequency center; keep high freq outer ring
    return (r > (1.0 - frac)).float()


@dataclass
class CloakConfig:
    mode: str = "dct"  # or "pixel"
    profile: str = "robust"
    eps: float = 6 / 255.0
    steps: int = 150
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # Surrogate (PixArt-Σ first)
    surrogate: str = "pixart"  # or "none"
    prompt: str = "a portrait of a person in studio lighting"
    guidance_scale: float = 5.0
    probe_steps: int = 4


def _sample_eot(img_t: torch.Tensor) -> tuple[torch.Tensor, dict]:
    # EOT: JPEG, resize, mild crop, color jitter
    x = img_t
    q = random.choice([60, 75, 85, 95])
    x = jpeg_diff(x[None], quality=q)[0]
    scale = random.choice([0.75, 0.9, 1.0, 1.1])
    x = resize_diff(x[None], scale=scale, mode="bilinear")[0]
    # center crop with ±6% jitter
    H, W = x.shape[-2:]
    jitter = 0.06
    ch = int(H * (1 - jitter * random.random()))
    cw = int(W * (1 - jitter * random.random()))
    top = (H - ch) // 2
    left = (W - cw) // 2
    x = x[:, top : top + ch, left : left + cw]
    x = F.interpolate(x[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    # color jitter small (brightness/contrast)
    b = 1.0 + random.uniform(-0.05, 0.05)
    c = 1.0 + random.uniform(-0.05, 0.05)
    mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - mean) * c + mean
    x = x * b
    draws = {
        "jpeg_q": q,
        "scale": scale,
        "crop": [int(top), int(left), int(ch), int(cw)],
        "brightness": float(b),
        "contrast": float(c),
    }
    return x.clamp(0, 1), draws


def _random_mask(h: int, w: int, area_range=(0.05, 0.4)) -> torch.Tensor:
    area = random.uniform(*area_range)
    target = int(h * w * area)
    # random rectangle
    mh = max(1, int(math.sqrt(target) * random.uniform(0.75, 1.25)))
    mw = max(1, int(math.sqrt(target) * random.uniform(0.75, 1.25)))
    mh = min(mh, h)
    mw = min(mw, w)
    top = random.randint(0, max(0, h - mh))
    left = random.randint(0, max(0, w - mw))
    m = torch.zeros(h, w)
    m[top : top + mh, left : left + mw] = 1.0
    # optional dilation/erosion
    if random.random() < 0.5:
        k = random.choice([1, 2, 3])
        pad = (k, k, k, k)
        kernel = torch.ones(1, 1, 2 * k + 1, 2 * k + 1)
        m4 = m[None, None]
        dil = (F.conv2d(F.pad(m4, pad, mode="replicate"), kernel) > 0).float()
        m = dil[0, 0]
    return m


def cloak_image(image: Image.Image, config: Dict) -> Image.Image:
    """Optimize a small perturbation to cloak identity.

    The current implementation provides a functional skeleton: it runs with
    JPEG/resize EOT, supports two parameterizations (pixel L_inf and DCT
    high-frequency masking), and blends losses. Advanced surrogate-driven
    terms degrade gracefully if unavailable.
    """
    cfg = CloakConfig(**config)
    _set_seed(cfg.seed)

    x0 = _pil_to_tensor(image).to(cfg.device)
    x = x0.clone()

    H, W = x.shape[-2:]
    if cfg.mode == "pixel":
        delta = torch.zeros_like(x, requires_grad=True)
        projector = lambda z: _project_linf((x0 + z).clamp(0, 1), x0, cfg.eps) - x0
    else:  # dct
        hf_mask = _high_freq_mask(H, W, frac=0.35).to(cfg.device)
        delta_dct = torch.zeros_like(x, requires_grad=True)

        def projector(z_dct: torch.Tensor) -> torch.Tensor:
            Z = torch.fft.fft2(x0)
            # Apply masked additive DCT-like perturbation via FFT as a stand-in
            Dz = torch.fft.ifft2(torch.fft.fft2(z_dct * hf_mask)).real
            y = (x0 + Dz).clamp(0, 1)
            # enforce L_inf budget on final image
            y = _project_linf(y, x0, cfg.eps)
            return y - x0

    # Losses
    early_loss = AttentionEarlyStepLoss(cfg_desync_weight=0.1, attn_weight=1.0, score_weight=1.0)
    latent_loss = LatentVarianceLoss(mode="LALE", pid_weight=0.0, simac_weight=0.0)
    id_loss = IdentityPreserveLoss(weight=0.15)
    jpeg_loss = JPEGConsistencyLoss(weight=0.05)

    opt = torch.optim.Adam([delta_dct if cfg.mode == "dct" else delta], lr=5e-2)

    manifest: List[Dict] = []
    # Precompute a mask and seam ring for mask-aware weighting
    mask = _random_mask(H, W)
    ring = compute_seam_ring(mask, inner=1, outer=3).to(cfg.device)

    # Optional: load PixArt-Σ surrogate for attention probing (non-differentiable)
    surrogate = None
    if cfg.surrogate.lower() in {"pixart", "pixart-sigma"}:
        try:
            surrogate = DiffusersSurrogate(model="pixart", device=cfg.device)
            if not surrogate.load():
                surrogate = None
        except Exception:
            surrogate = None
    for t in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        if cfg.mode == "pixel":
            delta_proj = projector(delta)  # type: ignore[arg-type]
        else:
            delta_proj = projector(delta_dct)  # type: ignore[arg-type]
        x_adv = (x0 + delta_proj).clamp(0, 1)

        # EOT sample
        x_eot, draws = _sample_eot(x_adv)

        # Surrogate-driven components (currently non-differentiable): probe periodically
        score_term = torch.zeros((), device=cfg.device, requires_grad=True)
        attn_term = torch.zeros((), device=cfg.device, requires_grad=True)
        total_early = early_loss()  # zero unless real tensors provided
        attn_stats = None
        if surrogate is not None and (t % 10 == 0 or t == cfg.steps - 1):
            try:
                # Stats (for quick monitoring)
                attn_stats = surrogate.sample_and_probe(
                    prompt=cfg.prompt, steps=cfg.probe_steps, guidance_scale=cfg.guidance_scale, subject_tokens=["person"]
                )
                # Maps (for diagnostic early-step loss value)
                early_val = None
                pack = surrogate.sample_attn_maps(prompt=cfg.prompt, steps=cfg.probe_steps, guidance_scale=cfg.guidance_scale)
                if pack and "attn_maps" in pack:
                    first = pack["attn_maps"][0]
                    Tk = first.shape[-1]
                    k = min(8, Tk)
                    subj_mask = torch.zeros(Tk)
                    subj_mask[-k:] = 1.0
                    maps = torch.stack(pack["attn_maps"], dim=0).mean(dim=0)  # (B,Tq,Tk)
                    sig = pack.get("sigma_weights", torch.ones(len(pack["attn_maps"])) )
                    # Compute diagnostic scalar (no gradient)
                    early_val = (
                        early_loss(attn_maps=maps, subject_mask=subj_mask, sigmas=sig)
                        .detach()
                        .cpu()
                        .item()
                    )
            except Exception:
                early_val = None

        # Latent variance (no encoder by default)
        total_latent = latent_loss()

        # Identity preservation (keep unedited closeness)
        total_id = id_loss(x0[None], x_adv[None])

        # JPEG/resize consistency
        total_jpeg = jpeg_loss(x_adv[None], jpeg_diff, resize_diff)

        # Emphasize boundary instability by weighting early/attn near ring
        boundary_weight = 1.0 + 0.5 * ring.mean()  # scalar proxy
        total = (
            0.6 * total_early * boundary_weight
            + 0.2 * attn_term * boundary_weight
            + 0.15 * total_id
            + 0.05 * total_jpeg
            + 0.1 * total_latent
        )
        assert not torch.isnan(total), "NaN loss encountered"
        total.backward()

        opt.step()

        # Keep delta within budget via projector composition
        if cfg.mode == "pixel":
            with torch.no_grad():
                delta.copy_(projector(delta))
        else:
            with torch.no_grad():
                delta_dct.copy_(delta_dct.clamp(-0.25, 0.25))

        if (t + 1) % 25 == 0 or t == 0:
            mrec = {
                "step": t + 1,
                "loss": float(total.detach().cpu().item()),
                "eot": draws,
            }
            if attn_stats is not None:
                mrec["attn_stats"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in attn_stats.items()}
            if 'early_val' in locals() and early_val is not None:
                mrec["early_loss_diag"] = float(early_val)
            manifest.append(mrec)

    y = (x0 + (projector(delta) if cfg.mode == "pixel" else projector(delta_dct))).clamp(0, 1)
    return _tensor_to_pil(y)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="input image path")
    ap.add_argument("--out", dest="out", required=True, help="output image path")
    ap.add_argument("--manifest", dest="manifest", default=None, help="optional manifest JSON path")
    ap.add_argument("--mode", choices=["pixel", "dct"], default="dct")
    ap.add_argument("--profile", choices=["fast", "robust"], default="robust")
    ap.add_argument("--eps", type=float, default=0.0235)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1337)
    # Surrogate options
    ap.add_argument("--surrogate", default="pixart", help="surrogate model: pixart|none")
    ap.add_argument("--prompt", default="a portrait of a person in studio lighting")
    ap.add_argument("--cfg", dest="guidance_scale", type=float, default=5.0)
    ap.add_argument("--probe_steps", type=int, default=4)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    img = Image.open(args.inp)
    cfg: Dict = {
        "mode": args.mode,
        "profile": args.profile,
        "eps": args.eps,
        "steps": args.steps,
        "seed": args.seed,
        "surrogate": args.surrogate,
        "prompt": args.prompt,
        "guidance_scale": args.guidance_scale,
        "probe_steps": args.probe_steps,
    }
    out = cloak_image(img, cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    if args.manifest:
        import json
        from datetime import datetime

        man = {
            "input": args.inp,
            "output": args.out,
            "mode": args.mode,
            "profile": args.profile,
            "eps": args.eps,
            "steps": args.steps,
            "seed": args.seed,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        # NOTE: per-step EOT draws are not persisted here to keep file light; enable if needed.
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(man, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
