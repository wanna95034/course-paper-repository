"""Offline zero-API end-to-end smoke test for KGQA-Hybrid."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["KGQA_LOAD_NEURAL"] = "0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app import app  # noqa: E402


def main() -> None:
    client = TestClient(app)
    r1 = client.get("/api/health")
    assert r1.status_code == 200, r1.text
    print("[Smoke] /api/health OK:", r1.json()["graph"])

    r2 = client.post(
        "/api/qa/ask",
        json={
            "question": "Federico Lebrón 的合作者在哪个机构工作？",
            "engine_name": "Hybrid-A*",
            "use_llm": False,
            "use_calibration": False,
            "use_reranker": False,
            "use_verifier": False,
        },
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["search"] and len(d2["search"]["all_found_answers"]) > 0
    print(f"[Smoke] /api/qa/ask OK: expanded={d2['search']['expanded_nodes']}, answers={len(d2['search']['all_found_answers'])}")

    r3 = client.post(
        "/api/search/compare",
        json={
            "start_entity_id": "A5092005408",
            "relations": ["合作", "任职于"],
            "answer_type": "机构",
            "budget": 100,
        },
    )
    assert r3.status_code == 200, r3.text
    print("[Smoke] /api/search/compare OK:", {k: v["expanded_nodes"] for k, v in r3.json()["results"].items()})
    print("[Smoke] ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
