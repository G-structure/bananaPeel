from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hooks import register_cross_attention_hooks, register_attn_tensor_hooks


class DiffusersSurrogate:
    """Best-effort wrapper to load a diffusers pipeline (PixArt-Σ or FLUX)
    and expose early-step attention statistics for validation.

    This is intentionally lightweight and degrades gracefully if models or
    network access are unavailable. It is primarily used to validate our
    attention hooks and gather early-step attention mass on subject tokens.
    """

    def __init__(self, model: str = "pixart", device: Optional[str] = None, dtype: Optional[torch.dtype] = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if torch.cuda.is_available() else torch.float32)
        self.pipe = None

    def load(self) -> bool:
        try:
            if self.model.lower() in {"pixart", "pixart-sigma", "pixart-sigma-xl"}:
                from diffusers import PixArtSigmaPipeline  # type: ignore

                self.pipe = PixArtSigmaPipeline.from_pretrained(
                    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", torch_dtype=self.dtype
                )
                self.pipe = self.pipe.to(self.device)
                return True
            elif self.model.lower() in {"flux", "flux.1", "flux1"}:
                try:
                    from diffusers import FluxPipeline  # type: ignore
                except Exception:
                    return False
                # A public FLUX pipeline may require auth; rely on env if available
                self.pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=self.dtype)
                self.pipe = self.pipe.to(self.device)
                return True
        except Exception:
            return False
        return False

    @contextmanager
    def attention_probe(self, subject_tokens: list[str], layers: str = "early"):
        if self.pipe is None:
            yield {}
            return
        with register_cross_attention_hooks(self.pipe, subject_tokens=subject_tokens, layers=layers, ring_mask=None) as rec:
            yield rec

    @torch.no_grad()
    def sample_and_probe(self, prompt: str, steps: int = 6, guidance_scale: float = 5.0, subject_tokens: Optional[list[str]] = None) -> Dict[str, Dict[str, float]]:
        if self.pipe is None:
            return {}
        if subject_tokens is None:
            # naive: pick last token(s) as subject proxy
            subject_tokens = ["person"]
        with self.attention_probe(subject_tokens=subject_tokens, layers="early") as rec:
            _ = self.pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance_scale)
        # convert tensors to floats
        out: Dict[str, Dict[str, float]] = {}
        for k, v in rec.items():
            try:
                out[k] = {kk: float(vv) for kk, vv in v.items()}
            except Exception:
                continue
        return out

    @torch.no_grad()
    def sample_attn_maps(self, prompt: str, steps: int = 6, guidance_scale: float = 5.0, layers: str = "early") -> Dict[str, Any]:
        """Run a short generation and capture averaged attention tensors from early layers.

        Returns a dict with keys:
        - attn_maps: List[Tensor (B,Tq,Tk)] possibly shorter than steps
        - sigma_weights: Tensor (L,) heuristic weights decaying over captures
        """
        if self.pipe is None:
            return {}
        with register_attn_tensor_hooks(self.pipe, layers=layers, limit=8) as bufs:
            _ = self.pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance_scale)
        if not bufs:
            return {}
        L = len(bufs)
        sigma_weights = torch.linspace(1.0, 0.3, steps=L)
        return {"attn_maps": bufs, "sigma_weights": sigma_weights}

    def get_step_weights(self, steps: int) -> torch.Tensor:
        """Return heuristic early-step weights based on the pipeline scheduler if available.

        If the pipeline exposes a scheduler with a notion of timesteps/sigmas, convert
        to a monotonically decreasing weight vector favoring early (noisier) steps.
        Fallback to linear decay.
        """
        device = self.device
        if self.pipe is None:
            return torch.linspace(1.0, 0.3, steps=steps, device=device)
        try:
            sched = getattr(self.pipe, "scheduler", None)
            if sched is None:
                return torch.linspace(1.0, 0.3, steps=steps, device=device)
            # Best-effort: many schedulers have set_timesteps and/or sigmas
            if hasattr(sched, "set_timesteps"):
                sched.set_timesteps(steps, device=device)
            if hasattr(sched, "sigmas"):
                s = sched.sigmas.float().to(device)
                s = (s - s.min()) / (s.max() - s.min() + 1e-6)
                # ensure length matches steps (trim or interpolate)
                if s.numel() != steps:
                    s = torch.linspace(1.0, 0.3, steps=steps, device=device)
                return s
        except Exception:
            pass
        return torch.linspace(1.0, 0.3, steps=steps, device=device)

    # -------------------- Option A: VAE latent access --------------------
    @torch.no_grad()
    def encode_image_to_latents(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Encode an input image tensor into VAE latents if available.

        Args:
            x: (B,3,H,W) in [0,1]
        Returns:
            latents: (B,C,H/8,W/8) or None if unavailable
        """
        if self.pipe is None:
            return None
        try:
            vae = getattr(self.pipe, "vae", None)
            if vae is None:
                return None
            # scale to [-1,1]
            xin = (x * 2.0 - 1.0)
            latents = vae.encode(xin).latent_dist.sample()
            # some VAEs scale latents by a constant (e.g., 0.18215 in SD)
            scale = getattr(self.pipe, "vae_scaling_factor", None)
            if scale is None:
                scale = getattr(vae, "scaling_factor", 1.0)
            latents = latents * float(scale)
            return latents
        except Exception:
            return None

    def encode_image_to_latents_grad(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Same as encode_image_to_latents but keeps gradients for use in losses."""
        if self.pipe is None:
            return None
        try:
            vae = getattr(self.pipe, "vae", None)
            if vae is None:
                return None
            xin = (x * 2.0 - 1.0)
            latents = vae.encode(xin).latent_dist.sample()
            scale = getattr(self.pipe, "vae_scaling_factor", None)
            if scale is None:
                scale = getattr(vae, "scaling_factor", 1.0)
            return latents * float(scale)
        except Exception:
            return None

    def early_attn_maps_with_grad(self, prompt: str, steps: int = 4, layers: str = "early") -> Dict[str, Any]:
        """Capture early attention tensors from the pipeline without detaching.

        Note: Requires running a short forward pass of the pipeline; this can be expensive
        and may not backprop to the input image unless the input is part of the forward.
        Use for weighting/diagnostics primarily.
        """
        if self.pipe is None:
            return {}
        try:
            with register_attn_tensor_hooks(self.pipe, layers=layers, limit=steps, requires_grad=True) as bufs:
                _ = self.pipe(prompt=prompt, num_inference_steps=max(steps, 4), guidance_scale=5.0)
            if not bufs:
                return {}
            L = len(bufs)
            sigma_weights = torch.linspace(1.0, 0.4, steps=L, device=bufs[0].device)
            return {"attn_maps": bufs, "sigma_weights": sigma_weights}
        except Exception:
            return {}

    # -------------------- Differentiable fallback path --------------------
    # When full PixArt/FLUX weights are not available (offline or gated), provide
    # a lightweight, differentiable attention over image patches to supply a
    # gradient-carrying proxy for early-step losses. This ensures the cloaker’s
    # optimization graph remains connected to pixel perturbations.

    class _TinyImageAttn(nn.Module):
        def __init__(self, patch: int = 16, dim: int = 64, heads: int = 4, layers: int = 2):
            super().__init__()
            self.patch = patch
            self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
            encoder_layers = []
            for _ in range(layers):
                encoder_layers.append(nn.MultiheadAttention(dim, heads, batch_first=True))
            self.enc = nn.ModuleList(encoder_layers)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], int]:
            # x: (B,3,H,W) -> tokens (B, T, D)
            B, C, H, W = x.shape
            feats = self.proj(x)  # (B, D, H/ps, W/ps)
            Bh, D, Hp, Wp = feats.shape
            tokens = feats.flatten(2).transpose(1, 2)  # (B, T, D)
            attn_maps = []
            h = tokens
            for blk in self.enc:
                h2, attn = blk(h, h, h, need_weights=True, average_attn_weights=False)
                # attn: (B, heads, T, T) -> avg over heads
                am = attn.mean(dim=1)
                attn_maps.append(am)
                h = h2
            # Stack attn maps across layers to emulate early-step captures: (S,B,T,T)
            A = torch.stack(attn_maps, dim=0)
            return h, A, (Hp, Wp), self.patch

    def differentiable_attn(self, x: torch.Tensor, steps: int = 4) -> Dict[str, Any]:
        """Return differentiable attention maps from a tiny image-attention proxy.

        Args:
            x: (B,3,H,W) in [0,1]
            steps: number of pseudo-early captures to weight

        Returns:
            dict with keys:
                attn_maps: Tensor (B, T, T)
                sigma_weights: Tensor (steps,) decaying weights (heuristic)
        """
        device = x.device
        # Lazily initialize a small proxy tied to image size by patches
        patch = 16 if min(x.shape[-2:]) >= 64 else 8
        dim = 64
        heads = 4
        layers = min(steps, 3)
        model = self._TinyImageAttn(patch=patch, dim=dim, heads=heads, layers=layers).to(device)
        # Keep model in eval to avoid dropout; gradients still flow to x through ops
        model.eval()
        _, attn, hw, patch = model(x)
        # attn: (S,B,T,T)
        sigma_weights = torch.linspace(1.0, 0.4, steps=attn.shape[0], device=device)
        return {"attn_maps": attn, "sigma_weights": sigma_weights, "token_hw": hw, "patch": patch}
