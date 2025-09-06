from __future__ import annotations

import torch

from banana_peel.hooks import compute_seam_ring, register_cross_attention_hooks


class TinyAttn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.MultiheadAttention(16, 2, batch_first=True)

    def forward(self, x):
        y, w = self.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        return y


def test_hooks_and_ring():
    model = TinyAttn()
    x = torch.randn(1, 8, 16)
    with register_cross_attention_hooks(model, subject_tokens=["person"], layers="all", ring_mask=None) as rec:
        _ = model(x)
    assert isinstance(rec, dict)

    mask = torch.zeros(32, 32)
    mask[8:24, 8:24] = 1
    ring = compute_seam_ring(mask, inner=1, outer=3)
    assert ring.shape == mask.shape
    assert torch.isfinite(ring).all()

