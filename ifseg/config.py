"""Configuration dataclasses, YAML I/O, and environment path resolution."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env_path(value: str) -> str:
    """Expand ``${VAR}`` environment variables in a path string."""
    def _replace(match: re.Match[str]) -> str:
        var = match.group(1)
        if var not in os.environ:
            raise KeyError(f"Required environment variable '{var}' is not set.")
        return os.environ[var]

    return _ENV_PATTERN.sub(_replace, value)


def get_env_paths() -> dict[str, Path]:
    """Return project directory paths from ``IFSEG_*`` environment variables."""
    required = ("IFSEG_DATA", "IFSEG_CACHE", "IFSEG_EXP")
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Source scripts/env.sh first."
        )
    paths = {
        "data": Path(os.environ["IFSEG_DATA"]),
        "cache": Path(os.environ["IFSEG_CACHE"]),
        "exp": Path(os.environ["IFSEG_EXP"]),
    }
    if os.environ.get("IFSEG_ROOT"):
        paths["root"] = Path(os.environ["IFSEG_ROOT"])
    return paths


@dataclass
class TeacherCfg:
    """Configuration for 2D teacher feature extraction."""

    model: str = "sam2.1_hiera_large"
    feature: str = "image_embed"
    pca_dim: int = 64


@dataclass
class ProtoCfg:
    """Configuration for prototype clustering and soft assignment."""

    M: int = 64
    beta: float = 20.0
    n_samples: int = 1_000_000


@dataclass
class EMCfg:
    """Configuration for EM mixture distillation."""

    T: int = 10
    a0: float = 1.0
    use_bg: bool = True
    downscale: int = 2


@dataclass
class ExactEMCfg:
    """Configuration for Task 4b/9 exact top-K continuous vMF EM."""

    K: int = 16
    kappa: float = 5.0
    T: int = 10
    prior_weight: float = 5.0
    use_bg: bool = True
    downscale: int = 2


@dataclass
class InteractCfg:
    """Configuration for ray-level click likelihood and interactive session."""

    representation: str = "ludvig_cont"
    query_type: str = "hybrid"
    gamma_f: float = 6.0
    gamma_x: float = 0.5
    kappa: float = 5.0
    rho: float = 0.05
    lam: float = 0.01
    lbfgs_steps: int = 50
    feat_source: str = "teacher"
    credit: str = "ray"
    crop: int = 16
    use_topk_ray: bool = True
    min_ray_weight: float = 1e-4


@dataclass
class EvalCfg:
    """Configuration for multi-view NoC and mask evaluation."""

    max_clicks: int = 20
    iou_thresholds: list[float] = field(default_factory=lambda: [0.85, 0.90])
    boundary_dilation: int = 3
    k_list: list[int] = field(default_factory=lambda: [1, 3, 5])


@dataclass
class Config:
    """Top-level experiment configuration."""

    teacher: TeacherCfg = field(default_factory=TeacherCfg)
    proto: ProtoCfg = field(default_factory=ProtoCfg)
    em: EMCfg = field(default_factory=EMCfg)
    exact_em: ExactEMCfg = field(default_factory=ExactEMCfg)
    interact: InteractCfg = field(default_factory=InteractCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    seed: int = 0


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def load_config(path: str | Path) -> Config:
    """Load a :class:`Config` from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(
        teacher=_merge_dataclass(TeacherCfg, raw.get("teacher")),
        proto=_merge_dataclass(ProtoCfg, raw.get("proto")),
        em=_merge_dataclass(EMCfg, raw.get("em")),
        exact_em=_merge_dataclass(ExactEMCfg, raw.get("exact_em")),
        interact=_merge_dataclass(InteractCfg, raw.get("interact")),
        eval=_merge_dataclass(EvalCfg, raw.get("eval")),
        seed=int(raw.get("seed", 0)),
    )


def save_config(cfg: Config, path: str | Path) -> None:
    """Save a :class:`Config` to a YAML file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)


def load_data_config(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load dataset root configuration from ``configs/data.yaml`` with env expansion."""
    if path is None:
        root = Path(os.environ.get("IFSEG_ROOT", Path(__file__).resolve().parent.parent))
        path = root / "configs" / "data.yaml"
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    datasets: dict[str, dict[str, Any]] = {}
    for name, entry in (raw.get("datasets") or {}).items():
        resolved: dict[str, Any] = {}
        enabled = bool(entry.get("enabled", True))
        for k, v in entry.items():
            if isinstance(v, str) and "${" in v and enabled:
                resolved[k] = expand_env_path(v)
            else:
                resolved[k] = v
        datasets[name] = resolved
    return datasets
