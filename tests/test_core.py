"""Core unit & integration tests for KGQA-Hybrid (runs offline without API key)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kgqa_hybrid.config import resolve_path  # noqa: E402
from kgqa_hybrid.ga import evaluate_theta  # noqa: E402
from kgqa_hybrid.graph import GraphRepository  # noqa: E402
from kgqa_hybrid.search import (  # noqa: E402
    HeuristicFeatureExtractor,
    MultiHopQuery,
    build_engine,
)
from kgqa_hybrid.search.features import MANUAL_THETA  # noqa: E402
from kgqa_hybrid.verifier import is_abstention_text, split_atomic_claims  # noqa: E402


@pytest.fixture(scope="module")
def graph() -> GraphRepository:
    return GraphRepository.from_dir(resolve_path("data"))


def test_graph_loaded_and_unified(graph: GraphRepository) -> None:
    s = graph.summary()
    assert s["num_entities"] >= 10000
    assert s["num_triples"] >= 55000
    assert s["num_evidence_docs"] == 3000
    assert "关键概念" in graph.relation_names


def test_all_seven_search_engines(graph: GraphRepository) -> None:
    extractor = HeuristicFeatureExtractor(graph)
    query = MultiHopQuery(
        question_id="t1",
        question_text="Federico Lebrón 的合作者在哪个机构工作？",
        start_entity_id="A5092005408",
        relation_constraints=("合作", "任职于"),
        answer_type_constraint="机构",
        max_hops=2,
    )
    for ename in ("BFS", "Manual-A*", "Legacy-GA-A*", "Improved-GA-A*", "MCTS", "Hybrid-A*", "Hybrid-MCTS"):
        eng = build_engine(ename, graph, extractor=extractor)
        res = eng.search(query, budget=100, seed=42)
        assert res.success, f"Engine {ename} failed on valid 2-hop query"
        assert len(res.winning_path) == 3
        assert len(res.tree_nodes) >= 3


def test_ga_fitness_modes(graph: GraphRepository) -> None:
    extractor = HeuristicFeatureExtractor(graph)
    query = MultiHopQuery(
        question_id="t1",
        question_text="2-hop test",
        start_entity_id="A5092005408",
        relation_constraints=("合作", "任职于"),
        answer_type_constraint="机构",
        max_hops=2,
    )
    gold = {"t1": {"I1291425158"}}
    m_leg = evaluate_theta(graph, extractor, MANUAL_THETA, [query], gold, budget=100, mode="legacy_saturated")
    m_imp = evaluate_theta(graph, extractor, MANUAL_THETA, [query], gold, budget=100, mode="improved_pareto")
    assert 0.0 <= m_leg.accuracy <= 1.0
    assert 0.0 <= m_imp.accuracy <= 1.0


def test_calibration_signed_tukey_preserves_signs() -> None:
    import torch
    from kgqa_hybrid.calibration import LearnableFeatureCalibrationUnit, signed_tukey_transform

    x = torch.tensor([[-4.0, 0.0, 9.0], [1.0, -0.25, 0.5]], dtype=torch.float32)
    y = signed_tukey_transform(x, lam=0.5)
    assert y[0, 0] < 0 and y[0, 2] > 0
    lfcu = LearnableFeatureCalibrationUnit(feat_dim=3, reduction=2)
    out = lfcu(x)
    assert out.shape == x.shape
    # Zero-initialized LFCU starts as exact identity
    assert torch.allclose(out, x, atol=1e-5)


def test_claim_splitting_and_abstention() -> None:
    claims = split_atomic_claims("该论文提出 ReasoNet 架构。同时引入强化学习控制终止状态。")
    assert len(claims) == 2
    assert is_abstention_text("证据不足，无法从现有证据中确认答案。")
    assert not is_abstention_text("ReasoNet 在机器阅读理解任务上表现优异。")


def test_fastapi_offline_contract() -> None:
    os.environ["KGQA_LOAD_NEURAL"] = "0"
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["qa_presets"]) == 4

    r_ask = client.post(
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
    assert r_ask.status_code == 200
    data = r_ask.json()
    assert data["search"] is not None
    assert len(data["search"]["all_found_answers"]) > 0
