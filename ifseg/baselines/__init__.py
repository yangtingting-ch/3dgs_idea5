"""Baseline adapters for Task 8 and Plan B (B2) unified benchmark evaluation."""

from ifseg.baselines.flashsplat_adapter import FlashSplatBaseline
from ifseg.baselines.ludvig_adapter import LUDVIGBaseline
from ifseg.baselines.ludvig_official import LUDVIGOfficialBaseline
from ifseg.baselines.saga_adapter import SAGABaseline, train_saga_features
from ifseg.baselines.sam2_prop_adapter import SAM2PropBaseline

__all__ = [
    "FlashSplatBaseline",
    "LUDVIGBaseline",
    "LUDVIGOfficialBaseline",
    "SAGABaseline",
    "SAM2PropBaseline",
    "train_saga_features",
]
