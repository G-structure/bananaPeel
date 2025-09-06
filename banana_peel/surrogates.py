from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Optional

import torch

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
