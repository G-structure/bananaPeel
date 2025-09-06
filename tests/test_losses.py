from __future__ import annotations

import torch

from banana_peel.losses import (
    AttentionEarlyStepLoss,
    IdentityPreserveLoss,
    JPEGConsistencyLoss,
    LatentVarianceLoss,
)


def test_latent_variance_loss_shapes_and_grad():
    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    crit = LatentVarianceLoss()
    loss = crit(latents=x)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert x.grad is not None


def test_attention_early_step_zero_inputs():
    crit = AttentionEarlyStepLoss()
    loss = crit()
    loss.backward()
    assert torch.isfinite(loss).item()


def test_jpeg_consistency_identity():
    x = torch.rand(1, 3, 32, 32, requires_grad=True)
    crit = JPEGConsistencyLoss()
    # Use identity fns to avoid external deps
    loss = crit(x, jpeg_fn=lambda a, quality=75: a, resize_fn=lambda a, scale=1.0, mode="bilinear": a)
    loss.backward()
    assert loss.item() == 0.0

