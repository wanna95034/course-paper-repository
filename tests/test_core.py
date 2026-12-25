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


def test_redundancy_ratio_bounded_in_unit_interval(graph: GraphRepository) -> None:
    """Regression test (P1 #4): redundancy_ratio must stay bounded in [0.0, 1.0] even on 4-hop BFS."""
    extractor = HeuristicFeatureExtractor(graph)
    query = MultiHopQuery(
        question_id="t4hop",
        question_text="4-hop BFS redundancy bound test",
        start_entity_id="A5092005408",
        relation_constraints=("合作", "合作", "任职于", "位于"),
        answer_type_constraint="国家",
        max_hops=4,
    )
    for ename in ("BFS", "Manual-A*", "Hybrid-A*", "MCTS"):
        eng = build_engine(ename, graph, extractor=extractor)
        res = eng.search(query, budget=100, seed=42)
        assert 0.0 <= res.redundancy_ratio <= 1.0, (
            f"{ename} produced out-of-bounds redundancy_ratio={res.redundancy_ratio}"
        )


def test_calibration_signed_tukey_and_shrinkage_dc() -> None:
    """Regression test: Signed-Tukey preserves signs, LFCU starts at identity, and DC produces valid prototypes."""
    import torch
    from kgqa_hybrid.calibration import (
        DistributionCalibrator,
        LearnableFeatureCalibrationUnit,
        signed_tukey_transform,
    )

    x = torch.tensor([[-4.0, 0.0, 9.0], [1.0, -0.25, 0.5]], dtype=torch.float32)
    y = signed_tukey_transform(x, lam=0.5)
    assert y[0, 0] < 0 and y[0, 2] > 0
    lfcu = LearnableFeatureCalibrationUnit(feat_dim=3, reduction=2)
    out = lfcu(x)
    assert out.shape == x.shape
    # Zero-initialized LFCU starts as exact identity
    assert torch.allclose(out, x, atol=1e-5)

    # Verify DistributionCalibrator moment transfer & shrinkage variance/covariance handling
    torch.manual_seed(42)
    feat_dim = 16
    base_feats = torch.cat([torch.randn(20, feat_dim) + c * 0.8 for c in range(5)], dim=0)
    base_labels = torch.repeat_interleave(torch.arange(5), 20)
    cal = DistributionCalibrator(feat_dim=feat_dim, use_tukey=True, signed_tukey=True, use_dc=True, top_k=3)
    cal.fit_base_stats(base_feats, base_labels)

    supp_feats = torch.randn(3, feat_dim)
    supp_labels = torch.tensor([0, 1, 2])
    cal_means, cal_vars = cal.calibrate_prototypes(supp_feats, supp_labels)
    assert cal_means.shape == (3, feat_dim)
    assert cal_vars.shape == (3, feat_dim)
    assert torch.isfinite(cal_means).all()
    assert (cal_vars > 0).all()

    # Verify shrinkage-covariance Gaussian virtual sample generation & classifier (Yang et al., ICLR 2021)
    assert cal.base_covs.shape == (5, feat_dim, feat_dim)
    gen = torch.Generator().manual_seed(42)
    aug_x, aug_y = cal.sample_calibrated_features(
        supp_feats, supp_labels, num_samples=10, cov_shrinkage=0.25, generator=gen
    )
    assert aug_x.shape == (3 + 3 * 10, feat_dim)
    assert aug_y.shape == (3 + 3 * 10,)
    assert torch.isfinite(aug_x).all()

    query_feats = torch.randn(6, feat_dim)
    preds = cal.classify_with_gaussian_dc(
        supp_feats, supp_labels, query_feats, num_samples=10, cov_shrinkage=0.25, reg=1.0, generator=gen
    )
    assert preds.shape == (6,)
    assert set(preds.tolist()).issubset({0, 1, 2})


def test_claim_splitting_and_abstention_regression() -> None:
    """Regression test (P0/P1): initials & abbreviations must NOT split claims; true abstentions detected cleanly."""
    claims = split_atomic_claims("该论文提出 ReasoNet 架构。同时引入强化学习控制终止状态。")
    assert len(claims) == 2
    # P0 regression: English initials & academic abbreviations must not split a single sentence
    name_claim = (
        "Federico Lebrón 的合作者分别任职于 Google (United States) "
        "(James Lee-Thorp、Sumit K. Sanghai) 和 University of Southern California (Michiel de Jong)。"
    )
    assert len(split_atomic_claims(name_claim)) == 1
    assert "Sumit K. Sanghai" in split_atomic_claims(name_claim)[0]
    abbr_claims = split_atomic_claims("Vaswani et al. proposed Transformer in the U.S. market. It achieved 28.4 BLEU.")
    assert len(abbr_claims) == 2
    assert "Vaswani et al." in abbr_claims[0]
    assert "U.S. market" in abbr_claims[0]
    assert is_abstention_text("证据不足，无法从现有证据中确认答案。")
    assert is_abstention_text("很抱歉，检索到的证据中未提及该问题的答案，无法确定。")
    assert not is_abstention_text("ReasoNet 在机器阅读理解任务上表现优异。")
    # e03/e08 regression: real long factual answers with a trailing caveat must NOT be flagged as abstention
    partial_caveat_e03 = (
        "根据证据，KBot 采用基于意图分类（intent classification）与自然语言理解（natural language understanding）"
        "的机器学习方法，用于理解用户意图并生成 SPARQL 查询；同时处理 myPersonality 社交网络数据集并加入现有知识库"
        "以扩展分析型查询能力。证据未明确列出模型的完整组成模块，故具体组成部分证据不足，无法从现有证据中确认答案。"
    )
    partial_caveat_e08 = (
        "该论文在五个基准数据集（five benchmark datasets）上与若干最先进方法（several state-of-the-art methods）"
        "进行了对比，实验结果表明其联合模型（joint model）优于这些方法。但证据未列出具体对比方法的名称，"
        "也未说明具体优势指标，因此无法从现有证据中确认具体对比对象与优势细节。"
    )
    assert not is_abstention_text(partial_caveat_e03)
    assert not is_abstention_text(partial_caveat_e08)


def test_demo_corpus_strict_isolation() -> None:
    """Online classic AI demo evidence pack must stay strictly isolated from offline experiments."""
    from kgqa_hybrid.pipeline import HybridReasoningPipeline

    pipe_offline = HybridReasoningPipeline(load_neural=False)
    assert pipe_offline.graph.summary()["num_evidence_docs"] == 3000
    assert len(pipe_offline._doc_list) == 3000
    assert pipe_offline._demo_doc_count == 0

    pipe_demo = HybridReasoningPipeline(load_neural=False, include_demo_corpus=True)
    assert pipe_demo.graph.summary()["num_evidence_docs"] == 3000
    assert pipe_demo._demo_doc_count == 28
    assert len(pipe_demo._doc_list) == 3028


def test_fastapi_offline_contract() -> None:
    os.environ["KGQA_LOAD_NEURAL"] = "0"
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["graph"]["num_evidence_docs"] == 3000
    assert r_health.json()["graph"]["demo_evidence_docs"] == 28

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["qa_presets"]) >= 4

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
