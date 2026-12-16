"""Unit tests for Plan B (B1) protocol: dev/test splits, stats, multi-seed clicks, NVOS scribbles."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from ifseg.data import list_scenes, load_scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.nvos_eval import load_nvos_scribbles, sample_scribble_clicks
from ifseg.eval.stats import bootstrap_ci, load_splits, paired_wilcoxon


def test_splits_disjoint_and_complete() -> None:
    splits = load_splits("configs/splits.yaml")
    for ds in ("spinnerf", "lerf_mask", "nvos"):
        dev = set(splits[ds]["dev"])
        test = set(splits[ds]["test"])
        assert dev and test
        assert dev.isdisjoint(test), f"{ds} dev/test overlap: {dev & test}"
        if os.environ.get("IFSEG_DATA"):
            all_scenes = set(list_scenes(ds))
            assert (dev | test) == all_scenes, f"{ds} split mismatch: {(dev | test) ^ all_scenes}"


def test_bootstrap_ci_and_wilcoxon() -> None:
    a = [0.80, 0.85, 0.90, 0.88, 0.82, 0.86]
    b = [0.60, 0.65, 0.70, 0.68, 0.62, 0.66]
    ci = bootstrap_ci(a, n_boot=1000, seed=0)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    w = paired_wilcoxon(a, b)
    assert w["mean_diff"] > 0.15
    assert w["p_value"] < 0.05
    w_same = paired_wilcoxon(a, a)
    assert w_same["p_value"] == 1.0


def test_next_click_multiseed_stays_inside_mask() -> None:
    gt = torch.zeros((64, 64), dtype=torch.bool)
    gt[16:48, 16:48] = True
    v0, xy0, pos0 = next_click({}, {"v": gt}, ["v"], first=True, rng=None)
    assert v0 == "v" and pos0 and bool(gt[xy0[1], xy0[0]])
    v1, xy1, _ = next_click({}, {"v": gt}, ["v"], first=True, rng=np.random.default_rng(1))
    v2, xy2, _ = next_click({}, {"v": gt}, ["v"], first=True, rng=np.random.default_rng(2))
    assert bool(gt[xy1[1], xy1[0]]) and bool(gt[xy2[1], xy2[0]])


def test_sample_scribble_clicks_and_nvos_contract() -> None:
    m = torch.zeros((50, 50), dtype=torch.bool)
    m[10:40, 20:25] = True
    pts = sample_scribble_clicks(m, n_points=5, seed=0)
    assert len(pts) == 5
    for x, y in pts:
        assert bool(m[y, x])

    if not os.environ.get("IFSEG_DATA"):
        pytest.skip("IFSEG_DATA not set")
    sc = load_scene("nvos", "fern")
    ref_cam, pos_m, neg_m = load_nvos_scribbles(sc)
    assert pos_m.shape == (ref_cam.height, ref_cam.width)
    assert neg_m.shape == (ref_cam.height, ref_cam.width)
    assert int(pos_m.sum()) > 10 and int(neg_m.sum()) > 10
