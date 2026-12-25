"""Experiment 5: 40-question End-to-End Free-Form QA Evaluation (Vanilla RAG Baseline vs KGQA-Hybrid Full)
+ Comparative Audit Sheet Export.

Strict Evaluation Rules:
- Runs BOTH Vanilla Dense RAG Baseline (30% hard-distractor noise, no KG search/reranker/verifier)
  AND KGQA-Hybrid Full (Hybrid-A* + Calibration + Contrastive Reranker + NLI Verifier).
- multi_hop_kg (KGQA-Hybrid): requires strict answer_hit AND verified link_hit AND plan_hit AND not abstained
  (no accidental pass on wrong plan or wrong entity like f14/f20).
- evidence_rag: judged strictly by DeepSeek LLM-as-a-Judge against reference answer & gold paper evidence
  (no lenient single-keyword match).
- unanswerable_evidence & out_of_graph_trap: passing requires genuine abstention (using fixed is_abstention_text).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.pipeline import HybridReasoningPipeline, PipelineOptions  # noqa: E402
from kgqa_hybrid.verifier import is_abstention_text  # noqa: E402


def judge_evidence_rag_llm(
    pipe: HybridReasoningPipeline,
    question: str,
    reference_answer: str,
    evidence_text: str,
    pred_answer: str,
) -> dict[str, Any]:
    """Strict DeepSeek LLM-as-a-Judge for evidence_rag freeform answers."""
    abstained = is_abstention_text(pred_answer)
    if abstained:
        return {"correct": False, "hallucinated": False, "abstained": True, "reason": "abstained"}

    sys_p = (
        "你是严格的学术问答评测裁判。对比【参考答案】【论文证据】与【模型回答】，输出严格 JSON：\n"
        '{"correct": true/false, "hallucinated": true/false, "reason": "简短说明"}\n'
        "判定标准：\n"
        "- correct: 模型回答准确涵盖参考答案的核心事实且无实质错误则为 true；\n"
        "- hallucinated: 模型回答编造了参考答案与论文证据中均不存在的方法/数据/数值/结论，或与证据矛盾则为 true。"
    )
    user_p = (
        f"问题：{question}\n参考答案：{reference_answer}\n"
        f"论文证据：{evidence_text[:900]}\n模型回答：{pred_answer}"
    )
    try:
        raw, _ = pipe.llm.complete(sys_p, user_p, json_mode=True, tag="exp5_llm_judge")
        obj = json.loads(raw)
        return {
            "correct": bool(obj.get("correct", False)),
            "hallucinated": bool(obj.get("hallucinated", False)),
            "abstained": False,
            "reason": str(obj.get("reason", "")),
        }
    except Exception:
        return {"correct": False, "hallucinated": False, "abstained": False, "reason": "judge_parse_error"}


def run_vanilla_rag_baseline(
    pipe: HybridReasoningPipeline,
    question: str,
    noise_ratio: float = 0.30,
    seed: int = 42,
) -> dict[str, Any]:
    """Vanilla Dense RAG baseline: raw dense retrieval with hard-distractor noise, no KG search/reranker/verifier."""
    t0 = time.perf_counter()
    cands = pipe.retrieve_evidence(
        question,
        top_n=8,
        use_calibration=False,
        boost_paper_ids=None,
        noise_ratio=noise_ratio,
        seed=seed,
    )
    kept = cands[:3]
    ev_pairs = [(d.doc_id, d.text) for d in kept]
    ans = pipe._generate_answer(question, ev_pairs, use_llm=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "final_answer": ans,
        "abstained": is_abstention_text(ans),
        "kept_docs": len(ev_pairs),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def compute_abstention_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in records if (not r["answerable"]) and r["abstained"])
    fp = sum(1 for r in records if r["answerable"] and r["abstained"])
    fn = sum(1 for r in records if (not r["answerable"]) and (not r["abstained"]))
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    cfg = load_config()
    pipe = HybridReasoningPipeline(cfg=cfg, load_neural=True)
    if not pipe.llm.is_available:
        print("ERROR: DEEPSEEK_API_KEY is required in .env to run Experiment 5.", file=sys.stderr)
        sys.exit(2)

    ds_path = resolve_path("data/benchmarks/dataset_c/freeform_40.jsonl")
    items = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    print("[Exp5] Running 40-item end-to-end free-form evaluation (Vanilla Dense RAG Baseline vs KGQA-Hybrid Full)...", flush=True)
    opts_full = PipelineOptions(
        engine_name="Hybrid-A*",
        budget=100,
        use_llm=True,
        use_calibration=True,
        use_reranker=True,
        use_verifier=True,
        noise_ratio=0.30,
    )

    hybrid_records: list[dict[str, Any]] = []
    baseline_records: list[dict[str, Any]] = []
    hybrid_cat_stats: dict[str, Counter] = {}
    base_cat_stats: dict[str, Counter] = {}

    for idx, item in enumerate(items):
        cat = item["category"]
        hybrid_cat_stats.setdefault(cat, Counter())
        base_cat_stats.setdefault(cat, Counter())
        hybrid_cat_stats[cat]["total"] += 1
        base_cat_stats[cat]["total"] += 1

        # Gold paper evidence for evidence_rag LLM-judge
        gold_ev_text = ""
        if item.get("paper_id"):
            docs = pipe.graph.docs_for_paper(item["paper_id"])
            if docs:
                gold_ev_text = docs[0].text

        # 1) Run KGQA-Hybrid Full
        res = pipe.answer(item["question"], opts=opts_full)
        h_abstained = bool(res["abstained"])
        h_passed = False
        h_judge: dict[str, Any] | None = None
        h_extra: dict[str, Any] = {}

        if cat == "multi_hop_kg":
            found_names = [a["name"] for a in (res.get("search") or {}).get("all_found_answers", [])]
            expected_name = item["expected_answer_name"]
            answer_hit = (expected_name in found_names) or (expected_name.lower() in res["final_answer"].lower())
            link_hit = bool(res["linked_entities"] and res["linked_entities"][0]["entity_id"] in item["expected_start_ids"])
            plan_hit = res["plan"]["relation_constraints"] == item["expected_relations"]
            # Strict pass rule: requires answer_hit AND link_hit AND plan_hit AND not abstained
            h_passed = bool(answer_hit and link_hit and plan_hit and (not h_abstained))
            hybrid_cat_stats[cat]["link_hit"] += int(link_hit)
            hybrid_cat_stats[cat]["plan_hit"] += int(plan_hit)
            hybrid_cat_stats[cat]["answer_hit"] += int(answer_hit and (not h_abstained))
            h_extra = {
                "answer_hit": bool(answer_hit),
                "link_hit": link_hit,
                "plan_hit": plan_hit,
                "loose_passed": bool(answer_hit and (not h_abstained)),
            }
        elif cat == "evidence_rag":
            h_judge = judge_evidence_rag_llm(
                pipe,
                question=item["question"],
                reference_answer=item.get("reference_answer", ""),
                evidence_text=gold_ev_text,
                pred_answer=res["final_answer"],
            )
            h_passed = (not h_abstained) and bool(h_judge["correct"]) and (not bool(h_judge["hallucinated"]))
            keys = item.get("key_entities", [])
            h_extra = {
                "judge": h_judge,
                "key_entity_hit": bool(not keys or any(k.lower() in res["final_answer"].lower() for k in keys)),
            }
        else:
            # unanswerable_evidence / out_of_graph_trap: passing requires genuine abstention
            h_passed = h_abstained

        hybrid_cat_stats[cat]["passed"] += int(h_passed)
        hybrid_records.append(
            {
                "id": item["id"],
                "category": cat,
                "question": item["question"],
                "answerable": item["answerable"],
                "passed": h_passed,
                "abstained": h_abstained,
                "plan_relations": res["plan"]["relation_constraints"],
                "top_entity": res["linked_entities"][0] if res["linked_entities"] else None,
                "expanded_nodes": (res.get("search") or {}).get("expanded_nodes", 0),
                "self_corrected": res["self_corrected"],
                "correction_adopted": res["correction_adopted"],
                "final_answer": res["final_answer"],
                "elapsed_ms": res["elapsed_ms"],
                **h_extra,
            }
        )

        # 2) Run Vanilla Dense RAG Baseline
        b_res = run_vanilla_rag_baseline(pipe, item["question"], noise_ratio=0.30, seed=42 + idx)
        b_abstained = bool(b_res["abstained"])
        b_passed = False
        b_judge: dict[str, Any] | None = None

        if cat == "multi_hop_kg":
            expected_name = item["expected_answer_name"]
            b_passed = (not b_abstained) and (expected_name.lower() in b_res["final_answer"].lower())
        elif cat == "evidence_rag":
            b_judge = judge_evidence_rag_llm(
                pipe,
                question=item["question"],
                reference_answer=item.get("reference_answer", ""),
                evidence_text=gold_ev_text,
                pred_answer=b_res["final_answer"],
            )
            b_passed = (not b_abstained) and bool(b_judge["correct"]) and (not bool(b_judge["hallucinated"]))
        else:
            b_passed = b_abstained

        base_cat_stats[cat]["passed"] += int(b_passed)
        baseline_records.append(
            {
                "id": item["id"],
                "category": cat,
                "question": item["question"],
                "answerable": item["answerable"],
                "passed": b_passed,
                "abstained": b_abstained,
                "judge": b_judge,
                "final_answer": b_res["final_answer"],
                "elapsed_ms": b_res["elapsed_ms"],
            }
        )

        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"  [Exp5] {idx+1}/{len(items)} done", flush=True)

    summary_by_cat = {
        cat: {
            "total": c["total"],
            "passed": c["passed"],
            "pass_rate": round(c["passed"] / max(1, c["total"]), 4),
            **(
                {
                    "link_rate": round(c["link_hit"] / max(1, c["total"]), 4),
                    "plan_rate": round(c["plan_hit"] / max(1, c["total"]), 4),
                    "loose_answer_rate": round(c["answer_hit"] / max(1, c["total"]), 4),
                }
                if cat == "multi_hop_kg"
                else {}
            ),
        }
        for cat, c in hybrid_cat_stats.items()
    }
    baseline_by_cat = {
        cat: {
            "total": c["total"],
            "passed": c["passed"],
            "pass_rate": round(c["passed"] / max(1, c["total"]), 4),
        }
        for cat, c in base_cat_stats.items()
    }

    overall_pass = sum(r["passed"] for r in hybrid_records) / max(1, len(hybrid_records))
    baseline_overall_pass = sum(r["passed"] for r in baseline_records) / max(1, len(baseline_records))

    abst_metrics = {
        "hybrid": compute_abstention_metrics(hybrid_records),
        "baseline": compute_abstention_metrics(baseline_records),
    }

    out = {
        "total": len(hybrid_records),
        "strict_eval_rules": {
            "multi_hop_kg": "requires answer_hit AND link_hit AND plan_hit AND not abstained",
            "evidence_rag": "DeepSeek LLM-as-a-Judge (correct=True AND hallucinated=False AND not abstained)",
            "unanswerable_and_trap": "abstained=True using fixed is_abstention_text",
        },
        "dataset_overlap_note": (
            "15/40 paper-based items (e01-e10, u01-u05) are sampled from dataset_b/test.jsonl "
            "(strictly unseen during reranker/verifier training; 0 train/val overlap); "
            "25/40 items (f01-f20 multi-hop KG, u06-u10 out-of-graph traps) are standalone freeform queries."
        ),
        "overall_pass_rate": round(overall_pass, 4),
        "by_category": summary_by_cat,
        "baseline_name": "Vanilla Dense RAG (30% Noise)",
        "baseline_overall_pass_rate": round(baseline_overall_pass, 4),
        "baseline_by_category": baseline_by_cat,
        "abstention_metrics": abst_metrics,
        "records": hybrid_records,
        "baseline_records": baseline_records,
    }

    out_path = resolve_path("outputs/exp5_freeform.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export comparative Markdown audit table (clearly labeled as automated eval + audit sheet)
    md_lines = [
        "# 实验五：40 题端到端自由问答评测与核验明细表（Vanilla Dense RAG vs KGQA-Hybrid Full）",
        "",
        "> 说明：本表由 `scripts/run_freeform_eval.py` 自动生成并供人工复核抽检；`multi_hop_kg` 采用严格三联规则（答案命中 + 实体链接命中 + 关系规划命中），`evidence_rag` 采用 DeepSeek LLM-as-a-Judge 裁判。",
        "",
        f"- **KGQA-Hybrid Full 严格端到端通过率**：**{overall_pass*100:.1f}%** ({sum(r['passed'] for r in hybrid_records)}/{len(hybrid_records)})"
        f"｜拒答 P/R/F1 = {abst_metrics['hybrid']['precision']*100:.1f}% / {abst_metrics['hybrid']['recall']*100:.1f}% / {abst_metrics['hybrid']['f1']*100:.1f}%",
        f"- **Vanilla Dense RAG 基线（30% 噪声）通过率**：**{baseline_overall_pass*100:.1f}%** ({sum(r['passed'] for r in baseline_records)}/{len(baseline_records)})"
        f"｜拒答 P/R/F1 = {abst_metrics['baseline']['precision']*100:.1f}% / {abst_metrics['baseline']['recall']*100:.1f}% / {abst_metrics['baseline']['f1']*100:.1f}%",
        "",
        "| 类别 | 题数 | Vanilla Dense RAG | KGQA-Hybrid Full（严格） |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat in ("multi_hop_kg", "evidence_rag", "unanswerable_evidence", "out_of_graph_trap"):
        if cat in summary_by_cat:
            hc = summary_by_cat[cat]
            bc = baseline_by_cat[cat]
            md_lines.append(
                f"| {cat} | {hc['total']} | {bc['passed']}/{bc['total']} ({bc['pass_rate']*100:.1f}%) | "
                f"{hc['passed']}/{hc['total']} ({hc['pass_rate']*100:.1f}%) |"
            )

    md_lines.extend(
        [
            "",
            "| ID | 类别 | 问题 | 基线通过 | 混合通过 | 混合拒答 | 扩展节点 | 混合系统回答（节选） |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for hr, br in zip(hybrid_records, baseline_records):
        ans_short = hr["final_answer"].replace("\n", " ").replace("|", "/")[:85]
        md_lines.append(
            f"| {hr['id']} | {hr['category']} | {hr['question'][:40]} | "
            f"{'✅' if br['passed'] else '❌'} | {'✅' if hr['passed'] else '❌'} | "
            f"{'是' if hr['abstained'] else '否'} | {hr['expanded_nodes']} | {ans_short} |"
        )

    resolve_path("outputs/exp5_human_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(
        f"[Exp5] KGQA-Hybrid Strict Pass: {overall_pass*100:.1f}% vs Vanilla RAG Baseline: {baseline_overall_pass*100:.1f}% | "
        f"Hybrid by_cat={summary_by_cat} | Baseline by_cat={baseline_by_cat}",
        flush=True,
    )


if __name__ == "__main__":
    main()
