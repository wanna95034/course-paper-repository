"""Configuration loader and path resolution utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and apply environment defaults."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    env_cfg = cfg.get("environment", {})
    if env_cfg.get("hf_home") and Path(env_cfg["hf_home"]).parent.exists():
        os.environ.setdefault("HF_HOME", str(env_cfg["hf_home"]))
    if env_cfg.get("torch_home") and Path(env_cfg["torch_home"]).parent.exists():
        os.environ.setdefault("TORCH_HOME", str(env_cfg["torch_home"]))
    if env_cfg.get("hf_endpoint"):
        os.environ.setdefault("HF_ENDPOINT", str(env_cfg["hf_endpoint"]))
    if env_cfg.get("use_hub_kernels"):
        os.environ.setdefault("USE_HUB_KERNELS", str(env_cfg["use_hub_kernels"]))
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
