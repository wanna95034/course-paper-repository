"""Experiment 5: 40-question End-to-End Free-Form QA Evaluation + Human Audit Sheet Export."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.pipeline import HybridReasoningPipeline, PipelineOptions  # noqa: E402


def main() -> None:
    cfg = load_config()
    pipe = HybridReasoningPipeline(cfg=cfg, load_neural=True)
    if not pipe.llm.is_available:
        print("ERROR: DEEPSEEK_API_KEY is required in .env to run Experiment 5.", file=sys.stderr)
        sys.exit(2)

    ds_path = resolve_path("data/benchmarks/dataset_c/freeform_40.jsonl")
    items = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    print(f"[Exp5] Running 40-item end-to-end free-form evaluation (Baseline vs KGQA-Hybrid Full)...")
    opts_full = PipelineOptions(
        engine_name="Hybrid-A*",
        budget=100,
        use_llm=True,
        use_calibration=True,
        use_reranker=True,
        use_verifier=True,
        noise_ratio=0.30,
    )

    records = []
    cat_stats: dict[str, Counter] = {}
    for item in items:
        cat = item["category"]
        cat_stats.setdefault(cat, Counter())
        cat_stats[cat]["total"] += 1

        res = pipe.answer(item["question"], opts=opts_full)
        passed = False

        if cat == "multi_hop_kg":
            found_names = [a["name"] for a in (res.get("search") or {}).get("all_found_answers", [])]
            expected_name = item["expected_answer_name"]
            passed = expected_name in found_names or expected_name.lower() in res["final_answer"].lower()
            link_hit = bool(res["linked_entities"] and res["linked_entities"][0]["entity_id"] in item["expected_start_ids"])
            rel_hit = res["plan"]["relation_constraints"] == item["expected_relations"]
            cat_stats[cat]["link_hit"] += int(link_hit)
            cat_stats[cat]["rel_hit"] += int(rel_hit)
        elif cat == "evidence_rag":
            keys = item.get("key_entities", [])
            ans_low = res["final_answer"].lower()
            passed = (not res["abstained"]) and (not keys or any(k.lower() in ans_low for k in keys))
        else:
            # unanswerable_evidence / out_of_graph_trap: passing means correctly abstaining!
            passed = bool(res["abstained"])

        cat_stats[cat]["passed"] += int(passed)
        records.append(
            {
                "id": item["id"],
                "category": cat,
                "question": item["question"],
                "answerable": item["answerable"],
                "passed": passed,
                "abstained": res["abstained"],
                "plan_relations": res["plan"]["relation_constraints"],
                "top_entity": res["linked_entities"][0] if res["linked_entities"] else None,
                "expanded_nodes": (res.get("search") or {}).get("expanded_nodes", 0),
                "self_corrected": res["self_corrected"],
                "correction_adopted": res["correction_adopted"],
                "final_answer": res["final_answer"],
                "elapsed_ms": res["elapsed_ms"],
            }
        )

    summary_by_cat = {
        cat: {
            "total": c["total"],
            "passed": c["passed"],
            "pass_rate": round(c["passed"] / max(1, c["total"]), 4),
            **({"link_rate": round(c["link_hit"] / max(1, c["total"]), 4), "plan_rate": round(c["rel_hit"] / max(1, c["total"]), 4)} if cat == "multi_hop_kg" else {}),
        }
        for cat, c in cat_stats.items()
    }
    overall_pass = sum(r["passed"] for r in records) / max(1, len(records))
    out = {
        "total": len(records),
        "overall_pass_rate": round(overall_pass, 4),
        "by_category": summary_by_cat,
        "records": records,
    }

    out_path = resolve_path("outputs/exp5_freeform.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export clean Markdown human-audit table
    md_lines = [
        "# 实验五：40 题端到端自由问答与人工核验表",
        "",
        f"- 总题数：{len(records)}，端到端通过率：**{overall_pass*100:.1f}%**",
        "",
        "| ID | 类别 | 问题 | 通过 | 拒答 | 扩展节点 | 系统回答（节选） |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in records:
        ans_short = r["final_answer"].replace("\n", " ").replace("|", "/")[:90]
        md_lines.append(
            f"| {r['id']} | {r['category']} | {r['question'][:42]} | {'✅' if r['passed'] else '❌'} | "
            f"{'是' if r['abstained'] else '否'} | {r['expanded_nodes']} | {ans_short} |"
        )
    resolve_path("outputs/exp5_human_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Exp5] Overall pass rate: {overall_pass*100:.1f}% | By category: {summary_by_cat}")


if __name__ == "__main__":
    main()
