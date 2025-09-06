from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_var(x: torch.Tensor, dim=None, keepdim=False) -> torch.Tensor:
    return torch.var(x, dim=dim, keepdim=keepdim, unbiased=False)


class LatentVarianceLoss(nn.Module):
    """LA/LE-style latent variance inflation with optional PID/SimAC.

    Operates on encoder latents/features when available. If not provided,
    returns a zero loss with a grad-preserving dummy (to avoid breaking the
    graph when composed).
    """

    def __init__(self, mode: str = "LALE", pid_weight: float = 0.0, simac_weight: float = 0.0):
        super().__init__()
        self.mode = mode.upper()
        self.pid_w = pid_weight
        self.simac_w = simac_weight

    def forward(self, latents: Optional[torch.Tensor] = None, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        if latents is None and features is None:
            # return 0 while still enabling backward
            return torch.zeros((), requires_grad=True, device="cuda" if torch.cuda.is_available() else "cpu")

        x = latents if latents is not None else features
        assert x is not None
        # x: (B, C, H, W) or (B, D)
        if x.ndim == 4:
            # aggregate spatial dims
            x_flat = x.view(x.shape[0], x.shape[1], -1)
        elif x.ndim == 2:
            x_flat = x.unsqueeze(-1)
        else:
            raise AssertionError("latents/features must be 2D or 4D tensor")

        # Latent Entropy (maximize variance across spatial)
        var_spatial = _safe_var(x_flat, dim=-1).mean()
        la = -var_spatial  # maximize variance → minimize negative variance

        # Laplace (encourage sparsity/heavy-tail across channels)
        med = x_flat.median(dim=-1, keepdim=True).values
        l1_dev = (x_flat - med).abs().mean()
        le = -l1_dev  # encourage heavy-tail by increasing mean absolute deviation

        loss = 0.0
        if "LA" in self.mode:
            loss = loss + la
        if "LE" in self.mode:
            loss = loss + le

        # Optional PID control baseline (stabilize mean/variance)
        if self.pid_w > 0:
            mean = x_flat.mean()
            var = _safe_var(x_flat)
            pid = mean.pow(2) + (var - 1.0).pow(2)
            loss = loss + self.pid_w * pid

        # Optional SimAC-like penalty: align per-channel covariance to diagonal
        if self.simac_w > 0:
            # Compute channel covariance (B-aggregated)
            cfeat = x_flat.mean(dim=-1)  # (B, C)
            cfeat = cfeat - cfeat.mean(dim=0, keepdim=True)
            cov = (cfeat.t() @ cfeat) / max(1, cfeat.shape[0] - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            simac = off_diag.pow(2).mean()
            loss = loss + self.simac_w * simac

        return loss


class AttentionEarlyStepLoss(nn.Module):
    """Penalize early-step score/velocity alignment and subject-token attention mass.

    Inputs should include per-step score/velocity predictions (or proxies), noise scales (sigmas),
    and attention maps for subject tokens. Also supports a cond/uncond branch desync penalty.
    """

    def __init__(self, cfg_desync_weight: float = 0.1, attn_weight: float = 1.0, score_weight: float = 1.0):
        super().__init__()
        self.cfg_w = cfg_desync_weight
        self.attn_w = attn_weight
        self.score_w = score_weight

    def forward(
        self,
        score_cond: Optional[torch.Tensor] = None,  # (B, ...)
        score_uncond: Optional[torch.Tensor] = None,  # (B, ...)
        sigmas: Optional[torch.Tensor] = None,  # (T,) or (B,)
        attn_maps: Optional[torch.Tensor] = None,  # (B,T_q,T_k) or (S,B,T_q,T_k)
        subject_mask: Optional[torch.Tensor] = None,  # (T_k,) mask of subject tokens
    ) -> torch.Tensor:
        device = score_cond.device if score_cond is not None else (
            score_uncond.device if score_uncond is not None else (attn_maps.device if attn_maps is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        )
        total = torch.zeros((), device=device, requires_grad=True)

        # Early score/velocity alignment (weighted by noise sigma)
        if score_cond is not None and score_uncond is not None and sigmas is not None:
            # prefer early/noisy steps: weight ~ sigma / sigma.max
            w = sigmas / (sigmas.max() + 1e-6)
            while w.ndim < score_cond.ndim:
                w = w.unsqueeze(-1)
            score_align = ((score_cond - score_uncond) ** 2 * w).mean()
            total = total + self.score_w * score_align

            # CFG branch desync (encourage divergence early)
            desync = (-(score_cond * score_uncond).mean())
            total = total + self.cfg_w * desync

        # Subject-token attention mass (discourage peaky focus on subject tokens)
        if attn_maps is not None:
            # Determine shape and compute subject-token mass
            if subject_mask is None:
                k = min(8, attn_maps.shape[-1])
                subject_mask = torch.zeros(attn_maps.shape[-1], device=attn_maps.device)
                subject_mask[-k:] = 1.0
            subj = subject_mask.view(1, 1, 1, -1)
            if attn_maps.ndim == 3:
                # (B,T_q,T_k)
                mass = (attn_maps * subj.squeeze(1)).sum(dim=-1).mean()
                total = total + self.attn_w * mass
            elif attn_maps.ndim == 4:
                # Could be (S,B,T_q,T_k) or (B,H,T_q,T_k). If sigmas matches first dim, treat as S.
                if sigmas is not None and attn_maps.shape[0] == sigmas.shape[0]:
                    A = attn_maps  # (S,B,T_q,T_k)
                    # weight by normalized sigmas (prefer early steps)
                    w = sigmas / (sigmas.max() + 1e-6)
                    w = w.view(-1, 1, 1, 1)
                    mass = (A * subj).sum(dim=-1).mean(dim=-1)  # (S,B)
                    mass = (mass * w.squeeze(-1).squeeze(-1).squeeze(-1)).mean()
                    total = total + self.attn_w * mass
                else:
                    # assume heads dimension, average over it
                    mass = (attn_maps.mean(dim=1) * subj.squeeze(1)).sum(dim=-1).mean()
                    total = total + self.attn_w * mass

        return total


class IdentityPreserveLoss(nn.Module):
    """Penalize deviation in InsightFace embedding between original and cloaked image.

    Expects input tensors in range [0,1] of shape (B,3,H,W). Uses a lazy-initialized
    embedding function from banana_peel.metrics.
    """

    def __init__(self, weight: float = 0.05):
        super().__init__()
        self.weight = weight
        self._embed = None

    def _init_embed(self):
        if self._embed is not None:
            return
        from .metrics import init_metrics

        lpips_model, face_analyzer = init_metrics()

        def embed(x: torch.Tensor) -> torch.Tensor:
            # x: (B,3,H,W) in [0,1]
            import numpy as np

            x = x.clamp(0, 1)
            x_np = (x.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).astype("uint8")
            embs = []
            for img in x_np:
                faces = face_analyzer.get(img)
                if len(faces) == 0:
                    # fallback: zero embedding
                    embs.append(torch.zeros(512))
                else:
                    embs.append(torch.from_numpy(faces[0].normed_embedding))
            return torch.stack(embs, dim=0).to(x.device)

        self._embed = embed

    def forward(self, orig: torch.Tensor, cloaked: torch.Tensor) -> torch.Tensor:
        self._init_embed()
        assert self._embed is not None
        e0 = self._embed(orig)
        e1 = self._embed(cloaked)
        e0 = F.normalize(e0, dim=-1)
        e1 = F.normalize(e1, dim=-1)
        cos = (e0 * e1).sum(dim=-1).mean()
        # penalize similarity → minimize cosine
        return self.weight * cos


class JPEGConsistencyLoss(nn.Module):
    """Enforce stability under differentiable JPEG+resize perturbations.

    Encourages the perturbation to be consistent after JPEG quantization and small resizes.
    """

    def __init__(self, weight: float = 0.05):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor, jpeg_fn, resize_fn) -> torch.Tensor:
        # x: (B,3,H,W) in [0,1]
        # Ensure all comparisons happen at the original resolution to avoid
        # broadcasting/shape mismatches when resize scales change HxW.
        B, C, H, W = x.shape
        xq = jpeg_fn(x, quality=75)
        xr_small = resize_fn(x, scale=0.9, mode="bilinear")
        xr = F.interpolate(xr_small, size=(H, W), mode="bilinear", align_corners=False)
        return self.weight * (F.l1_loss(x, xq) + F.l1_loss(x, xr))
