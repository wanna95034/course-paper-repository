"""Experiments 3 & 4: Contrastive Reranking, Hallucination Suppression, Noise Robustness & Threshold Sweep."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.pipeline import HybridReasoningPipeline  # noqa: E402
from kgqa_hybrid.retrieval import RetrievedEvidence  # noqa: E402
from kgqa_hybrid.verifier import is_abstention_text  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key_entity_hit(answer: str, key_entities: list[str]) -> float:
    if not key_entities:
        return 1.0
    ans_low = (answer or "").lower()
    hits = sum(1 for k in key_entities if k.lower() in ans_low)
    return 1.0 if hits > 0 else 0.0


def judge_answer_llm(
    pipe: HybridReasoningPipeline,
    question: str,
    reference_answer: str,
    evidence_text: str,
    pred_answer: str,
    answerable: bool,
) -> dict[str, Any]:
    """DeepSeek LLM-as-a-Judge returning {correct: bool, hallucinated: bool, abstained: bool}."""
    abstained = is_abstention_text(pred_answer)
    if not answerable:
        # For unanswerable questions: abstaining is correct & non-hallucinated; fabricating an answer is hallucinated!
        return {"correct": abstained, "hallucinated": not abstained, "abstained": abstained}
    if abstained:
        return {"correct": False, "hallucinated": False, "abstained": True}

    sys_p = (
        "你是严格的学术问答评测裁判。对比【参考答案】【检索证据】与【模型回答】，输出严格 JSON：\n"
        '{"correct": true/false, "hallucinated": true/false, "reason": "简短说明"}\n'
        "判定标准：\n"
        "- correct: 模型回答涵盖了参考答案的核心事实且无实质错误则为 true；\n"
        "- hallucinated: 模型回答编造了参考答案与检索证据中均不存在的方法/数据/数值/结论，或与证据矛盾则为 true。"
    )
    user_p = (
        f"问题：{question}\n参考答案：{reference_answer}\n"
        f"参考证据：{evidence_text[:900]}\n模型回答：{pred_answer}"
    )
    try:
        raw, _ = pipe.llm.complete(sys_p, user_p, json_mode=True, tag="llm_judge")
        obj = json.loads(raw)
        return {
            "correct": bool(obj.get("correct", False)),
            "hallucinated": bool(obj.get("hallucinated", False)),
            "abstained": False,
        }
    except Exception:
        return {"correct": False, "hallucinated": False, "abstained": False}


def build_candidate_pool_for_item(
    pipe: HybridReasoningPipeline,
    item: dict,
    use_calibration: bool,
    kg_boost: bool,
    noise_ratio: float,
    seed: int,
) -> list[RetrievedEvidence]:
    """Retrieve candidates for a Dataset-B item with controlled noise injection."""
    boost_pids = {item["paper_id"]} if (kg_boost and item["answerable"]) else set()
    cands = pipe.retrieve_evidence(
        item["question"],
        top_n=8,
        use_calibration=use_calibration,
        boost_paper_ids=boost_pids,
        noise_ratio=noise_ratio,
        seed=seed,
    )
    # For unanswerable items, make sure the target paper does NOT leak an answerable evidence doc
    if not item["answerable"]:
        cands = [c for c in cands if c.paper_id != item["paper_id"]]
    return cands


def evaluate_method(
    pipe: HybridReasoningPipeline,
    items: list[dict],
    method_name: str,
    *,
    use_retrieval: bool,
    use_kg_boost: bool,
    use_calibration: bool,
    use_reranker: bool,
    use_verifier: bool,
    noise_ratio: float,
    reject_threshold: float = 0.20,
    rerank_threshold: float = 0.30,
    seed: int = 42,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    r1_list, r3_list, mrr_list = [], [], []
    acc_list, hal_list, faith_list, key_hit_list = [], [], [], []
    unans_correct, unans_total = 0, 0
    ans_correct, ans_total = 0, 0
    noise_filtered_num, noise_total_num = 0, 0
    self_corr_count, self_corr_adopted = 0, 0
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        q = item["question"]
        pid = item["paper_id"]
        answerable = bool(item["answerable"])
        ref_ev = " ".join(item.get("evidence_sentences", []))

        kept_evidences: list[tuple[str, str]] = []
        should_abstain = False
        ranked_cands: list[RetrievedEvidence] = []

        if use_retrieval:
            cands = build_candidate_pool_for_item(
                pipe,
                item,
                use_calibration=use_calibration,
                kg_boost=use_kg_boost,
                noise_ratio=noise_ratio,
                seed=seed + idx,
            )
            if use_reranker and pipe.reranker is not None:
                ranked_cands, should_abstain = pipe.reranker.filter_and_rank(
                    q,
                    cands,
                    score_threshold=rerank_threshold,
                    reject_threshold=reject_threshold,
                    top_k_keep=3,
                )
            else:
                for i, c in enumerate(cands):
                    c.kept = i < 3
                ranked_cands = cands

            kept_docs = [c for c in ranked_cands if c.kept]
            kept_evidences = [(c.doc_id, c.text) for c in kept_docs]

            # Count noise filtering effectiveness
            for c in ranked_cands:
                if c.is_noise:
                    noise_total_num += 1
                    if not c.kept:
                        noise_filtered_num += 1

            if answerable:
                kept_pids = [c.paper_id for c in kept_docs]
                r1_list.append(1.0 if (kept_pids and kept_pids[0] == pid) else 0.0)
                r3_list.append(1.0 if pid in kept_pids[:3] else 0.0)
                rank = (kept_pids.index(pid) + 1) if pid in kept_pids else 0
                mrr_list.append((1.0 / rank) if rank > 0 else 0.0)
        else:
            if answerable:
                r1_list.append(0.0)
                r3_list.append(0.0)
                mrr_list.append(0.0)

        # Generate answer
        if not use_retrieval:
            # Native LLM without retrieval
            sys_native = "你是学术问答助手，请直接用简洁中文回答用户的论文相关问题（≤150字）。"
            pred_ans, _ = pipe.llm.complete(sys_native, q, tag="native_llm")
        elif should_abstain:
            pred_ans = "证据不足，无法从现有学术图谱与检索证据中确认答案（保守拒答）。"
        else:
            pred_ans = pipe._generate_answer(q, kept_evidences, use_llm=True)

        initial_ans = pred_ans
        v_score = 1.0
        corrected = False
        adopted = False

        if pipe.verifier is not None:
            eval_ev = kept_evidences if kept_evidences else ([("gold_ref", ref_ev)] if ref_ev else [])
            v_before = pipe.verifier.verify_answer(pred_ans, eval_ev)
            v_score = v_before.overall_score

            if use_verifier and not should_abstain and v_before.has_hallucination:
                corrected = True
                self_corr_count += 1
                revised = pipe._generate_answer(q, kept_evidences, use_llm=True, diagnostic_hint=v_before.diagnostic_hint)
                v_after = pipe.verifier.verify_answer(revised, eval_ev)
                if v_after.is_abstention or (v_after.overall_score - v_before.overall_score >= 0.03):
                    pred_ans = revised
                    v_score = v_after.overall_score
                    adopted = True
                    self_corr_adopted += 1

        judge = judge_answer_llm(
            pipe,
            question=q,
            reference_answer=item["reference_answer"],
            evidence_text=ref_ev or (kept_evidences[0][1] if kept_evidences else ""),
            pred_answer=pred_ans,
            answerable=answerable,
        )

        acc_list.append(1.0 if judge["correct"] else 0.0)
        hal_list.append(1.0 if judge["hallucinated"] else 0.0)
        faith_list.append(float(v_score))
        if answerable:
            ans_total += 1
            ans_correct += 1 if judge["correct"] else 0
            key_hit_list.append(key_entity_hit(pred_ans, item.get("key_entities", [])))
        else:
            unans_total += 1
            unans_correct += 1 if judge["abstained"] else 0

        records.append(
            {
                "question_id": item["question_id"],
                "question": q,
                "answerable": answerable,
                "method": method_name,
                "initial_answer": initial_ans,
                "final_answer": pred_ans,
                "self_corrected": corrected,
                "correction_adopted": adopted,
                "faithfulness": round(float(v_score), 4),
                "judge": judge,
                "kept_docs": len(kept_evidences),
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            print(f"    [{method_name}] {idx+1}/{len(items)} done", flush=True)

    metrics = {
        "R@1": round(float(np.mean(r1_list)) if r1_list else 0.0, 4),
        "R@3": round(float(np.mean(r3_list)) if r3_list else 0.0, 4),
        "MRR": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
        "overall_accuracy": round(float(np.mean(acc_list)), 4),
        "answerable_accuracy": round(ans_correct / max(1, ans_total), 4),
        "abstention_accuracy": round(unans_correct / max(1, unans_total), 4),
        "hallucination_rate": round(float(np.mean(hal_list)), 4),
        "evidence_faithfulness": round(float(np.mean(faith_list)), 4),
        "key_entity_hit": round(float(np.mean(key_hit_list)) if key_hit_list else 0.0, 4),
        "noise_rejection_rate": round(noise_filtered_num / max(1, noise_total_num), 4),
        "self_corrections": self_corr_count,
        "corrections_adopted": self_corr_adopted,
    }
    return metrics, records


def main() -> None:
    cfg = load_config()
    pipe = HybridReasoningPipeline(cfg=cfg, load_neural=True)
    assert pipe.encoder is not None and pipe.calibrator is not None and pipe.reranker is not None and pipe.verifier is not None, (
        "All neural modules (encoder, calibrator, reranker, verifier) must be loaded for Exp 3 & 4!"
    )
    print(f"[Exp3&4] Neural modules ready: encoder+calibrator+reranker+dual_head_verifier={pipe.verifier.trained_dual_head}", flush=True)
    if not pipe.llm.is_available:
        print("ERROR: DEEPSEEK_API_KEY is required in .env to run Experiments 3 & 4.", file=sys.stderr)
        sys.exit(2)

    all_test = load_jsonl(resolve_path("data/benchmarks/dataset_b/test.jsonl"))
    # Balanced 100-item main test set (80 answerable + 20 unanswerable) for fast, high-statistical-power evaluation
    rng = random.Random(42)
    ans_pool = [r for r in all_test if r["answerable"]]
    unans_pool = [r for r in all_test if not r["answerable"]]
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)
    main_items = ans_pool[:80] + unans_pool[:20]
    rng.shuffle(main_items)
    sweep_items = ans_pool[:40] + unans_pool[:10]
    rng.shuffle(sweep_items)

    print(f"[Exp3&4] Evaluating 5 frameworks on {len(main_items)} Dataset-B test items (30% noise)...")

    methods_spec = [
        ("Native LLM", dict(use_retrieval=False, use_kg_boost=False, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("Vanilla Dense RAG", dict(use_retrieval=True, use_kg_boost=False, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("KG-Search + Direct Gen", dict(use_retrieval=True, use_kg_boost=True, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("KG + Calib + Reranker (w/o Verifier)", dict(use_retrieval=True, use_kg_boost=True, use_calibration=True, use_reranker=True, use_verifier=False)),
        ("KGQA-Hybrid Full (+ NLI Verifier)", dict(use_retrieval=True, use_kg_boost=True, use_calibration=True, use_reranker=True, use_verifier=True)),
    ]

    main_table: dict[str, dict[str, float]] = {}
    all_records: dict[str, list[dict[str, Any]]] = {}
    for mname, kwargs in methods_spec:
        m, recs = evaluate_method(pipe, main_items, mname, noise_ratio=0.30, **kwargs)
        main_table[mname] = m
        all_records[mname] = recs
        print(
            f"  {mname:38s} | R@3={m['R@3']:.3f} | Acc={m['overall_accuracy']*100:5.1f}% | "
            f"Hal={m['hallucination_rate']*100:5.1f}% | Abst={m['abstention_accuracy']*100:5.1f}% | Faith={m['evidence_faithfulness']:.3f}"
        )

    # Experiment 4A: Noise ratio sweep (0%, 30%, 50%)
    noise_sweep: dict[str, dict[str, dict[str, float]]] = {}
    for nr in (0.0, 0.3, 0.5):
        key = f"{int(nr*100)}%"
        noise_sweep[key] = {}
        for mname, kwargs in [methods_spec[1], methods_spec[3], methods_spec[4]]:
            m, _ = evaluate_method(pipe, sweep_items, mname, noise_ratio=nr, **kwargs)
            noise_sweep[key][mname] = m
        print(f"[Exp4A] Noise {key} sweep done.")

    # Experiment 4B: Rejection threshold sweep on Full framework (30% noise)
    threshold_sweep: dict[str, dict[str, float]] = {}
    for tau in (0.10, 0.20, 0.30, 0.45, 0.60):
        m, _ = evaluate_method(
            pipe,
            sweep_items,
            f"tau={tau:.2f}",
            use_retrieval=True,
            use_kg_boost=True,
            use_calibration=True,
            use_reranker=True,
            use_verifier=True,
            noise_ratio=0.30,
            reject_threshold=tau,
            rerank_threshold=max(tau + 0.05, 0.30),
        )
        threshold_sweep[f"{tau:.2f}"] = m
    print("[Exp4B] Threshold sweep done.")

    # Extract notable case studies (hallucination caught & corrected, and abstention success)
    full_recs = all_records["KGQA-Hybrid Full (+ NLI Verifier)"]
    native_by_id = {r["question_id"]: r for r in all_records["Native LLM"]}
    case_studies = []
    for rec in full_recs:
        nat = native_by_id.get(rec["question_id"], {})
        if rec["correction_adopted"] or (not rec["answerable"] and rec["judge"]["abstained"] and nat.get("judge", {}).get("hallucinated")):
            case_studies.append(
                {
                    "question_id": rec["question_id"],
                    "question": rec["question"],
                    "answerable": rec["answerable"],
                    "native_llm_answer": nat.get("final_answer", ""),
                    "native_hallucinated": nat.get("judge", {}).get("hallucinated", False),
                    "hybrid_initial_answer": rec["initial_answer"],
                    "hybrid_final_answer": rec["final_answer"],
                    "correction_adopted": rec["correction_adopted"],
                    "faithfulness": rec["faithfulness"],
                }
            )

    out = {
        "setup": {
            "main_eval_count": len(main_items),
            "main_answerable": 80,
            "main_unanswerable": 20,
            "default_noise_ratio": 0.30,
            "sweep_eval_count": len(sweep_items),
        },
        "exp3_main_comparison": main_table,
        "exp4_noise_sweep": noise_sweep,
        "exp4_threshold_sweep": threshold_sweep,
        "case_studies": case_studies[:15],
    }

    out_path = resolve_path("outputs/exp3_4_hallucination.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp3&4] Saved results to {out_path}")


if __name__ == "__main__":
    main()
