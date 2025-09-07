# Tencent HunyuanWorld-1.0 is licensed under TENCENT HUNYUANWORLD-1.0 COMMUNITY LICENSE AGREEMENT
# THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA AND 
# IS EXPRESSLY LIMITED TO THE TERRITORY, AS DEFINED BELOW.
# By clicking to agree or by using, reproducing, modifying, distributing, performing or displaying 
# any portion or element of the Tencent HunyuanWorld-1.0 Works, including via any Hosted Service, 
# You will be deemed to have recognized and accepted the content of this Agreement, 
# which is effective immediately.

# For avoidance of doubts, Tencent HunyuanWorld-1.0 means the 3D generation models 
# and their software and algorithms, including trained model weights, parameters (including 
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code, 
# fine-tuning enabling code and other elements of the foregoing made publicly available 
# by Tencent at [https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0].

from .export_utils import process_file
from .perspective_utils import Perspective
from .general_utils import (
    pano_sheet_warping,
    depth_match,
    get_no_fg_img,
    get_fg_mask,
    get_bg_mask,
    spherical_uv_to_directions,
    get_filtered_mask,
    sheet_warping,
    seed_all,
    colorize_depth_maps,
)
__all__ = [
    "process_file", "pano_sheet_warping", "depth_match",
    "get_no_fg_img", "get_fg_mask", "get_bg_mask",
    "spherical_uv_to_directions", "get_filtered_mask",
    "sheet_warping", "seed_all", "colorize_depth_maps", "Perspective",
    "coords_grid", "build_depth_model", "pred_pano_depth"
]

# Lazy wrappers to avoid importing heavy pano depth deps (moge) at package import time
def coords_grid(*args, **kwargs):
    from .pano_depth_utils import coords_grid as _coords_grid
    return _coords_grid(*args, **kwargs)

def build_depth_model(*args, **kwargs):
    from .pano_depth_utils import build_depth_model as _build_depth_model
    return _build_depth_model(*args, **kwargs)

def pred_pano_depth(*args, **kwargs):
    from .pano_depth_utils import pred_pano_depth as _pred_pano_depth
    return _pred_pano_depth(*args, **kwargs)
