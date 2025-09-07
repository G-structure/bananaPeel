import numpy as _np

def intrinsics_to_fov(K, width=None, height=None):
    """
    Minimal intrinsics->FOV utility.
    K: array-like [..., 3, 3] (fx at [0,0], fy at [1,1])
    width/height: optional image size; if not provided, defaults to 512.

    Returns (fov_x_deg, fov_y_deg) as numpy arrays broadcast to leading dims.
    """
    K = _np.asarray(K)
    assert K.shape[-2:] == (3, 3), f"Expected (...,3,3) intrinsics, got {K.shape}"
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    w = 512 if width is None else int(width)
    h = 512 if height is None else int(height)
    # fov = 2 * atan(0.5 * size / f)
    fov_x = 2.0 * _np.arctan2(0.5 * w, _np.clip(fx, 1e-6, None))
    fov_y = 2.0 * _np.arctan2(0.5 * h, _np.clip(fy, 1e-6, None))
    # Convert to degrees to match downstream usage
    return _np.degrees(fov_x), _np.degrees(fov_y)


def image_uv(width, height):
    """
    Create per-pixel UV coordinates in [0,1] with half-pixel centers.
    Returns array of shape (H, W, 2) with (u, v) ordering.
    """
    w = int(width)
    h = int(height)
    u = (_np.arange(w, dtype=_np.float32) + 0.5) / max(1, w)
    v = (_np.arange(h, dtype=_np.float32) + 0.5) / max(1, h)
    uu, vv = _np.meshgrid(u, v, indexing="xy")
    return _np.stack([uu, vv], axis=-1)

