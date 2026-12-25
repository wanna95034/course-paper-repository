"""Prefetch lightweight Chinese NLP models onto D-drive HF_HOME cache via hf-mirror."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from huggingface_hub import snapshot_download  # noqa: E402
from kgqa_hybrid.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    models = [
        cfg["retrieval"]["encoder_model"],
        cfg["retrieval"]["reranker_model"],
        cfg["verifier"]["model_name"],
    ]
    print(f"[Prefetch] HF_HOME={os.environ.get('HF_HOME')} | HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
    for m in models:
        print(f"[Prefetch] Downloading {m} ...", flush=True)
        path = snapshot_download(repo_id=m, ignore_patterns=["*.h5", "*.ot", "*.msgpack", "flax_*", "tf_*"])
        print(f"[Prefetch] Ready: {m} -> {path}", flush=True)


if __name__ == "__main__":
    main()
