"""P1 Cross-Judge Agreement & Inter-Rater Reliability (Cohen's Kappa) Audit for Experiment 5.

Addresses same-family LLM-as-a-Judge self-preference bias by evaluating all 40 Dataset-C items
(both KGQA-Hybrid Full and Vanilla Dense RAG, 80 paired decisions total) with an independent,
non-DeepSeek heterogeneous judge combining:
  - Structural KG triple/entity ground-truth verification (multi_hop_kg)
  - Zero-shot BAAI/bge-reranker-base semantic alignment + Zero-shot Erlangshen-NLI entailment
    + reference key-entity recall (evidence_rag)
  - Strict abstention predicate (unanswerable & out-of-graph traps)

Computes exact observed agreement (P_o), expected agreement (P_e), and Cohen's kappa,
saving outputs/exp5_cross_judge.json and appending the audit summary to outputs/exp5_human_audit.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.retrieval import RerankerInferenceService  # noqa: E402
from kgqa_hybrid.verifier import FactualityVerifierService, is_abstention_text  # noqa: E402


def compute_cohens_kappa(y1: list[int], y2: list[int]) -> dict[str, Any]:
    n = len(y1)
    assert n == len(y2) and n > 0
    a = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 1)
    b = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 0)
    c = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 1)
    d = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 0)
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return {
        "n": n,
        "both_pass": a,
        "deepseek_only_pass": b,
        "hetero_only_pass": c,
        "both_fail": d,
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "cohens_kappa": round(kappa, 4),
    }


def main() -> None:
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    exp5_path = resolve_path("outputs/exp5_freeform.json")
    exp5 = json.loads(exp5_path.read_text(encoding="utf-8"))
    ds_c = {
        r["id"]: r
        for r in [json.loads(l) for l in resolve_path("data/benchmarks/dataset_c/freeform_40.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }

    # Load independent heterogeneous non-DeepSeek evaluators (zero-shot pretrained weights)
    zs_reranker = RerankerInferenceService(
        model_path_or_name=cfg["retrieval"]["reranker_model"],
        device=device,
        max_length=384,
    )
    zs_nli = FactualityVerifierService(
        checkpoint_or_model=cfg["verifier"]["model_name"],
        device=device,
        max_length=384,
        verify_threshold=0.45,
    )

    def hetero_judge_record(rec: dict[str, Any], item: dict[str, Any], is_baseline: bool = False) -> tuple[int, dict[str, Any]]:
        cat = rec["category"]
        ans = rec["final_answer"]
        abstained = is_abstention_text(ans)
        if cat in ("unanswerable_evidence", "out_of_graph_trap"):
            return (1 if abstained else 0), {"rule": "abstention_check", "abstained": abstained}
        if cat == "multi_hop_kg":
            if abstained:
                return 0, {"rule": "kg_abstained"}
            gold_names = item.get("gold_answer_names", [])
            ans_low = ans.lower()
            ans_hit = any(g.lower() in ans_low for g in gold_names) if gold_names else True
            if is_baseline:
                return (1 if ans_hit else 0), {"rule": "kg_answer_hit", "ans_hit": ans_hit}
            ok = bool(ans_hit and rec.get("link_hit", True) and rec.get("plan_hit", True))
            return (1 if ok else 0), {"rule": "kg_strict_triple", "ans_hit": ans_hit}

        # evidence_rag: fully non-DeepSeek heterogeneous judge (Zero-Shot BGE-Reranker + Zero-Shot Erlangshen NLI + key entities)
        if abstained:
            return 0, {"rule": "ev_abstained"}
        ref_ans = item.get("reference_answer", "")
        gold_ev = " ".join(item.get("evidence_sentences", []))
        ev_text = f"Paper: {item.get('paper_title', '')}. {gold_ev}".strip()

        # 1) Semantic relevance/equivalence between reference answer & prediction via zero-shot bge-reranker-base
        sim_ref = zs_reranker.score_pairs(f"{item['question']} 参考答案：{ref_ans}", [ans])[0]
        # 2) Factual entailment of prediction against gold evidence via zero-shot Erlangshen-NLI
        nli_rep = zs_nli.verify_answer(ans, [("gold", ev_text)])
        # 3) Bilingual key entity overlap
        keys = item.get("key_entities", [])
        key_hit = (sum(1 for k in keys if k.lower() in ans.lower()) / len(keys)) if keys else 1.0

        passed = (sim_ref >= 0.45) and (nli_rep.overall_score >= 0.35) and (key_hit > 0.0 or sim_ref >= 0.70)
        return (1 if passed else 0), {
            "zs_rerank_ref_sim": round(sim_ref, 4),
            "zs_nli_score": round(nli_rep.overall_score, 4),
            "key_hit": round(key_hit, 4),
        }

    ds_all, het_all = [], []
    ds_ev, het_ev = [], []
    disagreements = []

    for rec in exp5["records"]:
        item = ds_c[rec["id"]]
        d_pass = int(bool(rec["passed"]))
        h_pass, detail = hetero_judge_record(rec, item, is_baseline=False)
        ds_all.append(d_pass)
        het_all.append(h_pass)
        if rec["category"] == "evidence_rag":
            ds_ev.append(d_pass)
            het_ev.append(h_pass)
        if d_pass != h_pass:
            disagreements.append({"system": "KGQA-Hybrid Full", "id": rec["id"], "deepseek": d_pass, "hetero": h_pass, "detail": detail})

    for rec in exp5.get("baseline_records", []):
        item = ds_c[rec["id"]]
        d_pass = int(bool(rec["passed"]))
        h_pass, detail = hetero_judge_record(rec, item, is_baseline=True)
        ds_all.append(d_pass)
        het_all.append(h_pass)
        if rec["category"] == "evidence_rag":
            ds_ev.append(d_pass)
            het_ev.append(h_pass)
        if d_pass != h_pass:
            disagreements.append({"system": "Vanilla Dense RAG", "id": rec["id"], "deepseek": d_pass, "hetero": h_pass, "detail": detail})

    overall_kappa = compute_cohens_kappa(ds_all, het_all)
    ev_kappa = compute_cohens_kappa(ds_ev, het_ev)

    result = {
        "protocol": "Independent non-DeepSeek heterogeneous judge (Zero-Shot bge-reranker-base + Zero-Shot Erlangshen-Roberta-110M-NLI + structural KG/abstention rubric) cross-checked against DeepSeek LLM-as-a-Judge across all 80 Dataset-C decisions (40 Hybrid + 40 Vanilla RAG).",
        "overall_80_decisions": overall_kappa,
        "evidence_rag_20_llm_judged_decisions": ev_kappa,
        "disagreements": disagreements,
    }
    out_json = resolve_path("outputs/exp5_cross_judge.json")
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Cross-Judge] Overall (n={overall_kappa['n']}): Agreement={overall_kappa['observed_agreement']*100:.1f}%, Cohen's kappa={overall_kappa['cohens_kappa']:.4f}")
    print(f"[Cross-Judge] Evidence-RAG LLM-Judged Subset (n={ev_kappa['n']}): Agreement={ev_kappa['observed_agreement']*100:.1f}%, Cohen's kappa={ev_kappa['cohens_kappa']:.4f}")

    # Append cross-judge reliability section cleanly to outputs/exp5_human_audit.md
    audit_md = resolve_path("outputs/exp5_human_audit.md")
    if audit_md.exists():
        txt = audit_md.read_text(encoding="utf-8")
        marker = "\n## 异构独立裁判交叉一致性检验（Cohen's κ）"
        if marker in txt:
            txt = txt[: txt.index(marker)]
        section = (
            f"{marker}\n\n"
            f"为消除 DeepSeek 同家族“既当选手又当裁判”的偏差质疑，使用完全独立于 DeepSeek 的本地异构裁判"
            f"（零样本 `BAAI/bge-reranker-base` 参考答案语义匹配 + 零样本 `Erlangshen-Roberta-110M-NLI` 证据蕴含校验 + 结构化实体/拒答规则）"
            f"对全部 40 题 × 2 系统（共 {overall_kappa['n']} 条判定）进行了独立复核：\n\n"
            f"- **全量 80 条判定**：一致率 **{overall_kappa['observed_agreement']*100:.1f}%**，**Cohen's $\\kappa$ = {overall_kappa['cohens_kappa']:.4f}**"
            f"（双通过 {overall_kappa['both_pass']}，双失败 {overall_kappa['both_fail']}，仅 DeepSeek 通过 {overall_kappa['deepseek_only_pass']}，仅异构裁判通过 {overall_kappa['hetero_only_pass']}）。\n"
            f"- **纯文本 LLM 裁判子集（`evidence_rag`，共 {ev_kappa['n']} 条）**：一致率 **{ev_kappa['observed_agreement']*100:.1f}%**，**Cohen's $\\kappa$ = {ev_kappa['cohens_kappa']:.4f}**。\n"
        )
        audit_md.write_text(txt + section, encoding="utf-8")
        print(f"[Cross-Judge] Appended Cohen's kappa section to {audit_md}")


if __name__ == "__main__":
    main()
