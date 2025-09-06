"""BananaPeel privacy cloak package.

Provides dual-head defenses (latent-variance and attention/early-step)
with EOT over common perturbations to degrade identity transfer while
keeping visual fidelity high.

This module exposes a minimal public API:
- cloak_image: core entrypoint for programmatic use.

The heavy integrations (diffusers, InsightFace, LPIPS) are loaded lazily
to keep import-time fast and allow partial functionality without all
dependencies installed.
"""

from .cloaker import cloak_image  # noqa: F401

