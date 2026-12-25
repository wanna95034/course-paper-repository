"""Verify D-drive virtual environment, CUDA GPU, cache directories, and installed libraries."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    pkgs = [
        "torch",
        "transformers",
        "fastapi",
        "uvicorn",
        "pydantic",
        "sklearn",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "docx",
        "openai",
        "pytest",
    ]
    pkg_status = {p: bool(importlib.util.find_spec(p)) for p in pkgs}

    cuda_info: dict[str, object] = {"available": False}
    if pkg_status["torch"]:
        import torch

        cuda_info = {
            "torch_version": torch.__version__,
            "available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0,
        }

    report = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "on_d_drive": sys.executable.upper().startswith("D:"),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
        "torch_home": os.environ.get("TORCH_HOME"),
        "deepseek_key_configured": bool(os.environ.get("DEEPSEEK_API_KEY")),
        "cuda": cuda_info,
        "packages": pkg_status,
        "project_name": cfg["project"]["name"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    missing = [k for k, v in pkg_status.items() if not v]
    if missing:
        print(f"MISSING PACKAGES: {missing}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
