from __future__ import annotations

import contextlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F


@dataclass
class _HookState:
    handles: List[Any]
    records: Dict[str, Dict[str, torch.Tensor]]
    subject_tokens: List[str]
    layers: Union[str, List[str]]
    ring_mask: Optional[torch.Tensor]


def _module_is_attention(mod: torch.nn.Module, name: str) -> bool:
    cn = mod.__class__.__name__.lower()
    if any(k in cn for k in ("attention", "attn")):
        return True
    if any(k in name.lower() for k in ("attn", "attention", "cross_attn", "self_attn")):
        return True
    return False


def _should_hook_layer(name: str, layers: Union[str, Iterable[str]]) -> bool:
    if isinstance(layers, str):
        # allow patterns like "early", "all", or a prefix match
        key = layers.lower()
        if key in {"all", "*"}:
            return True
        if key in {"early", "first"}:
            # crude heuristic: layer indices like blocks.0..blocks.3
            return any((f".{i}." in name) or name.endswith(f".{i}") for i in range(0, 4))
        return key in name.lower()
    else:
        for pat in layers:  # type: ignore[assignment]
            if pat.lower() in name.lower():
                return True
    return False


@contextmanager
def register_cross_attention_hooks(
    pipe: Any,
    subject_tokens: List[str],
    layers: Union[str, List[str]] = "early",
    ring_mask: Optional[torch.Tensor] = None,
):
    """Attach forward hooks to attention modules and capture maps.

    This is a best-effort, model-agnostic hooker that targets modules whose
    name/class suggests (cross-/self-)attention. It records lightweight stats
    to `state.records` under keys {module_name: {"attn_mean", "attn_std"}}.

    Parameters
    - pipe: Diffusers/PixArt/FLUX pipeline or model object.
    - subject_tokens: list of prompt tokens considered the subject.
    - layers: pattern or list to select which layers to hook (e.g., "early").
    - ring_mask: optional HxW tensor with ring weights near mask seams.

    Yields
    - dict mapping module names to captured tensors/stats.
    """

    state = _HookState(handles=[], records={}, subject_tokens=subject_tokens, layers=layers, ring_mask=ring_mask)

    def _hook(name: str):
        def fn(mod: torch.nn.Module, inp: Tuple[torch.Tensor, ...], out: Any):
            try:
                # Attempt to infer an attention map from module internals or output
                attn_map: Optional[torch.Tensor] = None
                if isinstance(out, tuple) and len(out) and torch.is_tensor(out[0]) and out[0].ndim >= 3:
                    # Some attention modules return (hidden, attn_probs)
                    maybe = out[-1]
                    if torch.is_tensor(maybe) and maybe.ndim >= 3:
                        attn_map = maybe
                elif torch.is_tensor(out) and out.ndim >= 3 and out.shape[-2] == out.shape[-1]:
                    # Square map heuristic
                    attn_map = out

                if attn_map is None and len(inp) >= 1 and torch.is_tensor(inp[0]) and inp[0].ndim >= 3:
                    # Fall back: derive a proxy from input channel correlations
                    x = inp[0]
                    b, t, c = x.shape[0], x.shape[1], x.shape[-1]
                    # Compute a tiny proxy attn by channel-wise softmax of correlations
                    xx = F.normalize(x.reshape(b, t, -1), dim=-1)
                    attn_map = torch.einsum("btd,bsd->bts", xx, xx).softmax(dim=-1)

                if attn_map is not None:
                    # Aggregate token subset if we had a tokenizer; here we just compute stats
                    mean = attn_map.float().mean().detach().cpu()
                    std = attn_map.float().std().detach().cpu()
                    state.records[name] = {"attn_mean": mean, "attn_std": std}
            except Exception:
                # Keep going; hooks must be non-fatal
                pass

        return fn

    # Walk modules to attach hooks
    for name, mod in pipe.named_modules() if hasattr(pipe, "named_modules") else []:
        if not _module_is_attention(mod, name):
            continue
        if not _should_hook_layer(name, layers):
            continue
        try:
            h = mod.register_forward_hook(_hook(name))
            state.handles.append(h)
        except Exception:
            continue

    try:
        yield state.records
    finally:
        for h in state.handles:
            try:
                h.remove()
            except Exception:
                pass


@contextmanager
def register_attn_tensor_hooks(
    pipe: Any,
    layers: Union[str, List[str]] = "early",
    limit: int = 8,
    requires_grad: bool = False,
):
    """Capture averaged attention tensors for selected layers during a forward pass.

    Returns a list that will be populated in-place with up to `limit` attention tensors
    (averaged over heads), each of shape (B, T_q, T_k) or similar.
    """
    buffers: List[torch.Tensor] = []
    handles: List[Any] = []

    def _hook(name: str):
        def fn(mod: torch.nn.Module, inp: Tuple[torch.Tensor, ...], out: Any):
            nonlocal buffers
            if len(buffers) >= limit:
                return
            try:
                attn_map: Optional[torch.Tensor] = None
                if isinstance(out, tuple) and len(out) and torch.is_tensor(out[-1]) and out[-1].ndim >= 3:
                    attn_map = out[-1]
                elif torch.is_tensor(out) and out.ndim >= 3:
                    attn_map = out
                if attn_map is None:
                    return
                am = attn_map
                # Average over heads if present (B, H, T_q, T_k) -> (B, T_q, T_k)
                if am.ndim == 4:
                    am = am.mean(dim=1)
                if requires_grad:
                    # Keep on device and preserve gradient path
                    buffers.append(am)
                else:
                    am = am.detach().float().cpu()
                    buffers.append(am)
            except Exception:
                pass

        return fn

    for name, mod in pipe.named_modules() if hasattr(pipe, "named_modules") else []:
        if not _module_is_attention(mod, name):
            continue
        if not _should_hook_layer(name, layers):
            continue
        try:
            h = mod.register_forward_hook(_hook(name))
            handles.append(h)
        except Exception:
            continue

    try:
        yield buffers
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass


def compute_seam_ring(mask: torch.Tensor, inner: int = 1, outer: int = 3) -> torch.Tensor:
    """Compute a ring weight map around binary mask seams.

    Returns a HxW tensor with values in [0, 1], where pixels within the
    [inner, outer] distance from the mask boundary receive higher weights.

    Args:
        mask: Tensor of shape (H, W) in {0,1} or [0,1].
        inner: inner radius in pixels.
        outer: outer radius in pixels (>= inner).
    """
    assert mask.ndim == 2, "mask must be HxW tensor"
    h, w = mask.shape
    m = (mask > 0.5).float()
    # distance transform via iterative min-pooling trick
    device = m.device
    # Compute boundary as XOR of mask and eroded mask
    kernel = torch.ones(1, 1, 3, 3, device=device)
    pad = (1, 1, 1, 1)
    m4 = m[None, None]
    eroded = (F.conv2d(F.pad(m4, pad, mode="replicate"), kernel) == 9).float()
    boundary = (m4 - eroded).clamp(min=0.0)
    dist = torch.full((1, 1, h, w), float("inf"), device=device)
    dist[boundary > 0.0] = 0.0

    # Approximate distance by repeated min filter expansions
    for d in range(1, max(outer + 1, 2)):
        neigh = F.max_pool2d((dist == d - 1).float(), 3, stride=1, padding=1)
        dist[neigh > 0] = torch.minimum(dist[neigh > 0], torch.tensor(float(d), device=device))

    dist = dist[0, 0]
    ring = (dist >= inner) & (dist <= outer)
    ring = ring.float()
    # Smooth falloff within the ring
    ring_weights = torch.zeros_like(ring)
    if outer > inner:
        ring_weights[ring > 0] = 1.0 - (dist[ring > 0] - inner) / (outer - inner)
    else:
        ring_weights = ring
    return ring_weights.clamp(0, 1)
