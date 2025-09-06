from __future__ import annotations

import json
from pathlib import Path

import torch

from banana_peel.hooks import compute_seam_ring, register_cross_attention_hooks


class TinyAttention(torch.nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.q = torch.nn.Linear(dim, dim, bias=False)
        self.k = torch.nn.Linear(dim, dim, bias=False)
        self.v = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5), dim=-1)
        out = attn @ v
        return out, attn


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([TinyAttention(32) for _ in range(3)])

    def forward(self, x):
        attns = []
        for i, blk in enumerate(self.blocks):
            x, a = blk(x)
            attns.append(a)
        return x, attns


def main():
    Path("artifacts").mkdir(exist_ok=True, parents=True)
    model = TinyModel()
    x = torch.randn(1, 16, 32)
    with register_cross_attention_hooks(model, subject_tokens=["person"], layers="early", ring_mask=None) as rec:
        y, attns = model(x)
    # Save stats
    stats = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rec.items()}
    (Path("artifacts") / "attn_stats.json").write_text(json.dumps(stats, indent=2))
    print("Attention stats:", stats)

    # Seam ring sanity
    mask = torch.zeros(64, 64)
    mask[16:48, 16:48] = 1
    ring = compute_seam_ring(mask, inner=1, outer=3)
    assert torch.isfinite(ring).all()
    torch.save(ring, Path("artifacts") / "ring.pt")

    # Save three artifacts: stats, ring, and a dummy image tensor
    torch.save(torch.randn(3, 64, 64), Path("artifacts") / "dummy_image.pt")
    print("Saved artifacts in artifacts/")


if __name__ == "__main__":
    main()
