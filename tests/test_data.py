"""Tests for dataset adapters (SPIn-NeRF, NVOS, LERF-Mask)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ifseg.data import list_scenes, load_scene


def _has_env_data() -> bool:
    return bool(os.environ.get("IFSEG_DATA")) and Path(os.environ["IFSEG_DATA"]).is_dir()


@pytest.mark.skipif(not _has_env_data(), reason="IFSEG_DATA not available")
@pytest.mark.parametrize(
    "dataset,scene_name",
    [
        ("spinnerf", "1"),
        ("nvos", "fern"),
        ("lerf_mask", "figurines"),
    ],
)
def test_dataset_adapter_contract(dataset: str, scene_name: str) -> None:
    scenes = list_scenes(dataset)
    assert scene_name in scenes

    scene = load_scene(dataset, scene_name)
    assert scene.dataset == dataset
    assert scene.name == scene_name
    assert len(scene.cameras) > 0

    train_cams = scene.cameras_by_split("train")
    test_cams = scene.cameras_by_split("test")
    assert len(train_cams) > 0
    assert len(test_cams) > 0

    cam_map = scene.camera_map()
    for cam in scene.cameras:
        assert cam.K.shape == (3, 3)
        assert cam.viewmat.shape == (4, 4)
        assert cam.width > 0 and cam.height > 0
        assert Path(cam.image_path).is_file()

    assert len(scene.objects) > 0
    for obj in scene.objects:
        assert len(obj.masks) > 0
        for cam_name, mask in obj.masks.items():
            assert cam_name in cam_map
            cam = cam_map[cam_name]
            assert mask.shape == (cam.height, cam.width)
            assert mask.dtype == __import__("torch").bool
