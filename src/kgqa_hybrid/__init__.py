"""KGQA-Hybrid: Multi-Hop Knowledge Graph Reasoning with Calibration and Hallucination Verification."""

from __future__ import annotations

import os
from pathlib import Path

# Guard against transformers 5.x hub kernel network requests and keep caches on D drive by default
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

_DEFAULT_CACHE_ROOT = Path("D:/deepseekWorkspace/aiLastExam/.ai_cache")
if _DEFAULT_CACHE_ROOT.exists():
    os.environ.setdefault("HF_HOME", str(_DEFAULT_CACHE_ROOT / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(_DEFAULT_CACHE_ROOT / "torch"))

__version__ = "1.0.0"
