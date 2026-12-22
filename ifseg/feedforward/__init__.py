"""Feed-forward 2D-3D interactive 3DGS segmentation modules."""

from ifseg.feedforward.backbone import SceneSplatBackbone
from ifseg.feedforward.dataset import (
    DEFAULT_SCANNET_3DGS_ROOT,
    gaussian_model_to_scenesplat_dict,
    list_scannet_3dgs_scenes,
    load_scannet_3dgs_scene,
    voxelize_3dgs,
)

__all__ = [
    "DEFAULT_SCANNET_3DGS_ROOT",
    "SceneSplatBackbone",
    "gaussian_model_to_scenesplat_dict",
    "list_scannet_3dgs_scenes",
    "load_scannet_3dgs_scene",
    "voxelize_3dgs",
]
