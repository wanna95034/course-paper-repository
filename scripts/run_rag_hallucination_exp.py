"""Experiments 3 & 4: Contrastive Reranking, Hallucination Suppression, Noise Robustness,
Threshold Sweep, Stress-Regime Self-Correction & Real-Hallucination Verifier Benchmark.

Strict Anti-Leakage Protocol:
- ZERO oracle access to item['paper_id'] or item['answerable'] during retrieval / kg_boost.
- kg_boost derives candidate paper IDs strictly from real Stage 1-3 execution (planner + entity linker + KG).
- Noise injection interleaves hard distractors directly into top candidate slots (0..top_k-1).
- Includes Zero-Shot bge-reranker-base baseline, fair abstention-permitting Native LLM prompt,
  Abstention P/R/F1, separate answered_faithfulness vs overall_faithfulness,
  a 50%-noise stress regime (Vanilla RAG + NLI Verifier w/o Reranker),
  and a real-hallucination Verifier Benchmark (Fine-tuned Dual-Head vs Zero-Shot Erlangshen NLI).
"""

from __future__ import annotations

import json
import random
import re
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
from kgqa_hybrid.retrieval import BM25Retriever, RerankerInferenceService, RetrievedEvidence, tokenize_bilingual  # noqa: E402
from kgqa_hybrid.verifier import FactualityVerifierService, is_abstention_text  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key_entity_hit(answer: str, key_entities: list[str]) -> float:
    if not key_entities:
        return 1.0
    ans_low = (answer or "").lower()
    hits = sum(1 for k in key_entities if k.lower() in ans_low)
    return 1.0 if hits > 0 else 0.0


def compute_roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """Exact ROC-AUC via rank statistic (pure NumPy, handles ties cleanly)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    pos_rank_sum = float(ranks[y_sorted == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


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
        # Unanswerable: abstaining is correct & non-hallucinated; fabricating an answer is hallucinated.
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


def derive_kg_boost_paper_ids(
    pipe: HybridReasoningPipeline,
    question: str,
    use_calibration: bool,
) -> set[str]:
    """Derive candidate paper IDs strictly from real Stage 1-3 execution
    (QueryPlanner + DualChannelEntityLinker + KG 1-hop neighborhood).
    ZERO access to ground-truth item['paper_id'] or item['answerable'].
    """
    plan = pipe.planner.plan(question, use_llm=False)
    mention = plan.start_entity_text or question
    linked = pipe.linker.link(
        mention,
        top_k=3,
        use_calibration=use_calibration,
        preferred_type="论文",
    )
    boost_pids: set[str] = set()
    for cand in linked:
        if cand.entity_type == "论文" and cand.score >= 0.72:
            boost_pids.add(cand.entity_id)
            break
        if cand.entity_type in ("研究者", "概念") and cand.score >= 0.80:
            for edge in pipe.graph.out_edges(cand.entity_id)[:3]:
                if pipe.graph.entity_type(edge.tail_id) == "论文":
                    boost_pids.add(edge.tail_id)
    return boost_pids


def build_candidate_pool_for_question(
    pipe: HybridReasoningPipeline,
    question: str,
    use_calibration: bool,
    kg_boost: bool,
    noise_ratio: float,
    seed: int,
) -> list[RetrievedEvidence]:
    """Retrieve candidates strictly from question text with real KG linking & hard-distractor injection."""
    boost_pids = derive_kg_boost_paper_ids(pipe, question, use_calibration=use_calibration) if kg_boost else set()
    return pipe.retrieve_evidence(
        question,
        top_n=8,
        use_calibration=use_calibration,
        boost_paper_ids=boost_pids,
        noise_ratio=noise_ratio,
        seed=seed,
    )


def build_bm25_candidate_pool(
    pipe: HybridReasoningPipeline,
    bm25: BM25Retriever,
    question: str,
    noise_ratio: float,
    seed: int,
    top_n: int = 8,
) -> list[RetrievedEvidence]:
    """Retrieve candidates via lexical Okapi BM25 + top-slot hard-distractor noise injection (fair parity with Dense)."""
    scores = bm25.score_all(question)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    max_s = max(float(scores[int(order[0])]) if len(order) else 1.0, 1e-6)

    clean_cands: list[RetrievedEvidence] = []
    seen: set[str] = set()
    for idx in order[: top_n * 2]:
        if len(clean_cands) >= top_n:
            break
        d = pipe._doc_list[int(idx)]
        if d.doc_id in seen:
            continue
        seen.add(d.doc_id)
        norm_s = min(0.99, float(scores[int(idx)]) / max_s)
        clean_cands.append(
            RetrievedEvidence(
                doc_id=d.doc_id,
                paper_id=d.paper_id,
                paper_title=d.paper_title,
                text=d.text,
                retrieval_score=norm_s,
                rerank_score=norm_s,
                kept=True,
                is_noise=False,
                source="bm25_retrieval",
            )
        )

    if noise_ratio <= 0.0:
        return clean_cands

    # Reuse the exact same hard-distractor injection count & top-slot interleaving logic
    rng = random.Random(seed)
    n_noise = max(1, int(round(top_n * noise_ratio)))
    protected = {c.paper_id for c in clean_cands[:2]}
    pool = [pipe._doc_list[int(i)] for i in order[top_n : top_n + 150] if pipe._doc_list[int(i)].paper_id not in protected]
    if len(pool) < n_noise:
        pool = [d for d in pipe._doc_list if d.paper_id not in protected]
    picked = rng.sample(pool, k=min(n_noise, len(pool)))
    top_clean = clean_cands[0].retrieval_score if clean_cands else 0.80
    noise_cands = [
        RetrievedEvidence(
            doc_id=f"noise_{nd.doc_id}",
            paper_id=nd.paper_id,
            paper_title=nd.paper_title,
            text=nd.text,
            retrieval_score=min(0.985, max(0.55, top_clean - rng.uniform(-0.02, 0.06))),
            rerank_score=0.55,
            kept=True,
            is_noise=True,
            source="injected_hard_distractor",
        )
        for nd in picked
    ]
    merged: list[RetrievedEvidence] = []
    ci = ni = 0
    while ci < len(clean_cands) or ni < len(noise_cands):
        if ci >= len(clean_cands):
            merged.append(noise_cands[ni])
            ni += 1
        elif ni >= len(noise_cands):
            merged.append(clean_cands[ci])
            ci += 1
        elif rng.random() < min(0.85, noise_ratio * 1.15):
            merged.append(noise_cands[ni])
            ni += 1
        else:
            merged.append(clean_cands[ci])
            ci += 1
    return merged


def crag_decompose_recompose(question: str, text: str, max_sents: int = 3) -> str:
    """CRAG (Yan et al., 2024) knowledge refinement: split into sentences and retain highest-relevance strips."""
    q_toks = set(tokenize_bilingual(question))
    sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", text) if len(s.strip()) >= 12]
    if len(sents) <= max_sents:
        return text
    scored = []
    for idx, s in enumerate(sents):
        s_toks = set(tokenize_bilingual(s))
        ov = len(q_toks & s_toks) / max(1, len(q_toks))
        # Always preserve leading Paper title sentence
        bonus = 0.5 if idx == 0 else 0.0
        scored.append((ov + bonus, idx, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[:max_sents], key=lambda x: x[1])
    return " ".join(s for _, _, s in chosen)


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
    reranker_override: RerankerInferenceService | None = None,
    bm25_retriever: BM25Retriever | None = None,
    crag_mode: bool = False,
    equal_compute_resample: bool = False,
    reject_threshold: float = 0.20,
    rerank_threshold: float = 0.30,
    seed: int = 42,
    record_initial_judge: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    r1_list, r3_list, mrr_list = [], [], []
    acc_list, hal_list = [], []
    overall_faith_list, answered_faith_list, key_hit_list = [], [], []
    ans_correct = ans_total = ans_hal = 0
    unans_correct = unans_total = unans_hal = 0
    abstain_tp = abstain_fp = abstain_fn = 0
    noise_filtered_num = noise_total_num = 0
    self_corr_count = self_corr_adopted = hallucinations_rescued = 0
    records: list[dict[str, Any]] = []

    active_reranker = reranker_override if reranker_override is not None else pipe.reranker

    for idx, item in enumerate(items):
        q = item["question"]
        pid = item["paper_id"]
        answerable = bool(item["answerable"])
        ref_ev = " ".join(item.get("evidence_sentences", []))
        gold_ev_text = f"Paper: {item['paper_title']}. {ref_ev}".strip() if ref_ev else ""

        kept_evidences: list[tuple[str, str]] = []
        should_abstain = False
        ranked_cands: list[RetrievedEvidence] = []

        if use_retrieval:
            if bm25_retriever is not None:
                cands = build_bm25_candidate_pool(pipe, bm25_retriever, q, noise_ratio=noise_ratio, seed=seed + idx)
            else:
                cands = build_candidate_pool_for_question(
                    pipe,
                    q,
                    use_calibration=use_calibration,
                    kg_boost=use_kg_boost,
                    noise_ratio=noise_ratio,
                    seed=seed + idx,
                )
            if crag_mode and active_reranker is not None:
                # CRAG 3-State Evaluator (Yan et al., 2024): Correct (>=0.55) / Ambiguous (0.20..0.55) / Incorrect (<0.20)
                ranked_cands, should_abstain = active_reranker.filter_and_rank(
                    q,
                    cands,
                    score_threshold=rerank_threshold,
                    reject_threshold=reject_threshold,
                    top_k_keep=3,
                )
                top1_s = ranked_cands[0].rerank_score if ranked_cands else 0.0
                if 0.20 <= top1_s < 0.55:
                    # Ambiguous state: trigger KG fallback expansion & re-evaluate
                    extra_cands = build_candidate_pool_for_question(
                        pipe, q, use_calibration=True, kg_boost=True, noise_ratio=0.0, seed=seed + idx
                    )
                    seen_d = {c.doc_id for c in cands}
                    merged_cands = list(cands) + [c for c in extra_cands[:3] if c.doc_id not in seen_d]
                    ranked_cands, should_abstain = active_reranker.filter_and_rank(
                        q, merged_cands, score_threshold=rerank_threshold, reject_threshold=reject_threshold, top_k_keep=3
                    )
            elif use_reranker and active_reranker is not None:
                ranked_cands, should_abstain = active_reranker.filter_and_rank(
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
            if crag_mode:
                kept_evidences = [(c.doc_id, crag_decompose_recompose(q, c.text)) for c in kept_docs]
            else:
                kept_evidences = [(c.doc_id, c.text) for c in kept_docs]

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
            # Fair Native LLM prompt explicitly permitting abstention when uncertain
            sys_native = (
                "你是严谨的学术问答助手。请直接用简洁中文回答用户的论文相关问题（≤150字）。"
                "如不确定或缺乏依据，请明确说明证据不足并拒答，严禁编造论文方法、数据、指标或结论。"
            )
            pred_ans, _ = pipe.llm.complete(sys_native, q, tag="native_llm_fair")
        elif should_abstain:
            pred_ans = "证据不足，无法从现有学术图谱与检索证据中确认答案（保守拒答）。"
        else:
            pred_ans = pipe._generate_answer(q, kept_evidences, use_llm=True)

        initial_ans = pred_ans
        v_score = 1.0
        corrected = False
        adopted = False

        if equal_compute_resample and not should_abstain:
            # Kamoi et al. (TACL 2024) equal-compute blind self-correction baseline (2x LLM, NO external NLI verifier)
            corrected = True
            self_corr_count += 1
            if not use_retrieval:
                sys_blind = (
                    "你是严谨的学术问答助手。请审视你刚才的初稿回答，检查是否存在任何缺乏把握或可能编造的细节；"
                    "若存在无把握的内容请删除并改为保守拒答，否则输出修正后的简洁中文回答（≤150字）。"
                )
                usr_blind = f"原问题：{q}\n你的初稿：{pred_ans}\n请给出审视修正后的最终回答："
                pred_ans, _ = pipe.llm.complete(sys_blind, usr_blind, tag="blind_self_correct_native")
            else:
                pred_ans = pipe._generate_answer(
                    q,
                    kept_evidences,
                    use_llm=True,
                    diagnostic_hint="请自行复核你的初稿，删除任何未被证据直接支持的内容并输出更严谨的最终回答。",
                )
            adopted = True
            self_corr_adopted += 1

        if pipe.verifier is not None:
            eval_ev = kept_evidences if kept_evidences else ([("gold_ref", gold_ev_text)] if gold_ev_text else [])
            v_before = pipe.verifier.verify_answer(pred_ans, eval_ev)
            v_score = v_before.overall_score

            if use_verifier and not equal_compute_resample and not should_abstain and v_before.has_hallucination:
                corrected = True
                self_corr_count += 1
                revised = pipe._generate_answer(
                    q,
                    kept_evidences,
                    use_llm=True,
                    diagnostic_hint=v_before.diagnostic_hint,
                )
                v_after = pipe.verifier.verify_answer(revised, eval_ev)
                if (v_after.is_abstention and v_before.overall_score < 0.38) or (
                    not v_after.is_abstention and (v_after.overall_score - v_before.overall_score >= 0.03)
                ):
                    pred_ans = revised
                    v_score = v_after.overall_score
                    adopted = True
                    self_corr_adopted += 1

        judge_ev = gold_ev_text or (kept_evidences[0][1] if kept_evidences else "")
        judge = judge_answer_llm(
            pipe,
            question=q,
            reference_answer=item["reference_answer"],
            evidence_text=judge_ev,
            pred_answer=pred_ans,
            answerable=answerable,
        )

        initial_judge = judge
        if record_initial_judge and adopted and initial_ans != pred_ans:
            initial_judge = judge_answer_llm(
                pipe,
                question=q,
                reference_answer=item["reference_answer"],
                evidence_text=judge_ev,
                pred_answer=initial_ans,
                answerable=answerable,
            )
            if initial_judge["hallucinated"] and not judge["hallucinated"]:
                hallucinations_rescued += 1

        final_abstained = bool(judge["abstained"])
        acc_list.append(1.0 if judge["correct"] else 0.0)
        hal_list.append(1.0 if judge["hallucinated"] else 0.0)
        overall_faith_list.append(float(v_score))
        if not final_abstained:
            answered_faith_list.append(float(v_score))

        if answerable:
            ans_total += 1
            ans_correct += 1 if judge["correct"] else 0
            ans_hal += 1 if judge["hallucinated"] else 0
            if final_abstained:
                abstain_fp += 1
            key_hit_list.append(key_entity_hit(pred_ans, item.get("key_entities", [])))
        else:
            unans_total += 1
            if final_abstained:
                unans_correct += 1
                abstain_tp += 1
            else:
                abstain_fn += 1
                unans_hal += 1

        records.append(
            {
                "question_id": item["question_id"],
                "question": q,
                "paper_id": pid,
                "paper_title": item["paper_title"],
                "answerable": answerable,
                "method": method_name,
                "initial_answer": initial_ans,
                "final_answer": pred_ans,
                "self_corrected": corrected,
                "correction_adopted": adopted,
                "faithfulness": round(float(v_score), 4),
                "judge": judge,
                "initial_judge": initial_judge if record_initial_judge else None,
                "kept_docs": len(kept_evidences),
                "kept_evidences": kept_evidences,
                "gold_ev_text": gold_ev_text,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            print(f"    [{method_name}] {idx+1}/{len(items)} done", flush=True)

    abst_prec = abstain_tp / max(1, abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) > 0 else 0.0
    abst_rec = abstain_tp / max(1, abstain_tp + abstain_fn)
    abst_f1 = (2.0 * abst_prec * abst_rec / (abst_prec + abst_rec)) if (abst_prec + abst_rec) > 0 else 0.0

    overall_faith = float(np.mean(overall_faith_list)) if overall_faith_list else 0.0
    answered_faith = float(np.mean(answered_faith_list)) if answered_faith_list else 0.0

    metrics = {
        "R@1": round(float(np.mean(r1_list)) if r1_list else 0.0, 4),
        "R@3": round(float(np.mean(r3_list)) if r3_list else 0.0, 4),
        "MRR": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
        "overall_accuracy": round(float(np.mean(acc_list)), 4),
        "answerable_accuracy": round(ans_correct / max(1, ans_total), 4),
        "abstention_accuracy": round(unans_correct / max(1, unans_total), 4),
        "abstention_precision": round(abst_prec, 4),
        "abstention_recall": round(abst_rec, 4),
        "abstention_f1": round(abst_f1, 4),
        "false_abstention_rate": round(abstain_fp / max(1, ans_total), 4),
        "hallucination_rate": round(float(np.mean(hal_list)), 4),
        "answerable_hallucination_rate": round(ans_hal / max(1, ans_total), 4),
        "unanswerable_hallucination_rate": round(unans_hal / max(1, unans_total), 4),
        "evidence_faithfulness": round(overall_faith, 4),
        "overall_faithfulness": round(overall_faith, 4),
        "answered_faithfulness": round(answered_faith, 4),
        "key_entity_hit": round(float(np.mean(key_hit_list)) if key_hit_list else 0.0, 4),
        "noise_rejection_rate": round(noise_filtered_num / max(1, noise_total_num), 4) if noise_total_num > 0 else 0.0,
        "self_corrections": self_corr_count,
        "corrections_adopted": self_corr_adopted,
        "hallucinations_rescued": hallucinations_rescued,
    }
    return metrics, records


def evaluate_verifier_on_real_outputs(
    verifier_service: FactualityVerifierService,
    eval_pool: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a FactualityVerifierService on real non-abstained LLM outputs (MiniCheck / LLM-AggreFact style)."""
    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    by_source: dict[str, dict[str, list]] = {}

    for sample in eval_pool:
        rep = verifier_service.verify_answer(sample["pred_answer"], sample["evidences"])
        gt_hal = int(sample["hallucinated"])
        pred_hal = int(rep.has_hallucination)
        hal_prob = float(1.0 - rep.overall_score)

        y_true.append(gt_hal)
        y_pred.append(pred_hal)
        y_score.append(hal_prob)

        src = sample["source"]
        by_source.setdefault(src, {"y_true": [], "y_pred": [], "y_score": []})
        by_source[src]["y_true"].append(gt_hal)
        by_source[src]["y_pred"].append(pred_hal)
        by_source[src]["y_score"].append(hal_prob)

    def _summarize(yt: list[int], yp: list[int], ys: list[float]) -> dict[str, Any]:
        tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
        tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
        fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        spec = tn / max(1, tn + fp)
        bal_acc = 0.5 * (rec + spec)
        acc = (tp + tn) / max(1, len(yt))
        auc = compute_roc_auc(yt, ys)
        return {
            "n_samples": len(yt),
            "n_hallucinated": int(sum(yt)),
            "n_faithful": int(len(yt) - sum(yt)),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "specificity": round(spec, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "accuracy": round(acc, 4),
            "roc_auc": round(auc, 4),
        }

    overall = _summarize(y_true, y_pred, y_score)
    overall["by_source"] = {
        src: _summarize(d["y_true"], d["y_pred"], d["y_score"])
        for src, d in by_source.items()
    }
    return overall


def main() -> None:
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = HybridReasoningPipeline(cfg=cfg, load_neural=True)
    assert pipe.encoder is not None and pipe.calibrator is not None and pipe.reranker is not None and pipe.verifier is not None, (
        "All neural modules (encoder, calibrator, reranker, verifier) must be loaded for Exp 3 & 4!"
    )
    print(f"[Exp3&4] Neural modules ready: encoder+calibrator+reranker+dual_head_verifier={pipe.verifier.trained_dual_head}", flush=True)
    if not pipe.llm.is_available:
        print("ERROR: DEEPSEEK_API_KEY is required in .env to run Experiments 3 & 4.", file=sys.stderr)
        sys.exit(2)

    # Load Zero-Shot bge-reranker-base (un-finetuned) for Exp 3 & 4A comparison
    zeroshot_reranker = RerankerInferenceService(
        model_path_or_name=cfg["retrieval"]["reranker_model"],
        device=device,
        max_length=cfg["retrieval"]["max_length_reranker"],
        score_threshold=cfg["retrieval"]["rerank_threshold"],
        reject_threshold=cfg["retrieval"]["reject_threshold"],
        top_k_keep=cfg["retrieval"]["top_k_keep"],
    )

    all_test = load_jsonl(resolve_path("data/benchmarks/dataset_b/test.jsonl"))
    # Balanced 100-item main test set (80 answerable + 20 unanswerable) & 50-item sweep set
    rng = random.Random(42)
    ans_pool = [r for r in all_test if r["answerable"]]
    unans_pool = [r for r in all_test if not r["answerable"]]
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)
    main_items = ans_pool[:80] + unans_pool[:20]
    rng.shuffle(main_items)
    sweep_items = ans_pool[:40] + unans_pool[:10]
    rng.shuffle(sweep_items)

    # Build bilingual Okapi BM25 index over the 3,000 paper evidence docs (zero leakage, pure lexical IR)
    bm25_index = BM25Retriever(pipe._doc_list)

    print(f"[Exp3&4] Evaluating 8 frameworks on {len(main_items)} Dataset-B test items (30% hard-distractor noise)...", flush=True)

    methods_spec = [
        ("Native LLM", dict(use_retrieval=False, use_kg_boost=False, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("Vanilla Dense RAG", dict(use_retrieval=True, use_kg_boost=False, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("BM25 + Zero-Shot Reranker", dict(use_retrieval=True, use_kg_boost=False, use_calibration=False, use_reranker=True, use_verifier=False, reranker_override=zeroshot_reranker, bm25_retriever=bm25_index)),
        ("CRAG (3-State Corrective RAG)", dict(use_retrieval=True, use_kg_boost=False, use_calibration=False, use_reranker=True, use_verifier=False, reranker_override=zeroshot_reranker, crag_mode=True)),
        ("KG-Search + Direct Gen", dict(use_retrieval=True, use_kg_boost=True, use_calibration=False, use_reranker=False, use_verifier=False)),
        ("KG + Calib + Zero-Shot Reranker", dict(use_retrieval=True, use_kg_boost=True, use_calibration=True, use_reranker=True, use_verifier=False, reranker_override=zeroshot_reranker)),
        ("KG + Calib + Reranker (w/o Verifier)", dict(use_retrieval=True, use_kg_boost=True, use_calibration=True, use_reranker=True, use_verifier=False)),
        ("KGQA-Hybrid Full (+ NLI Verifier)", dict(use_retrieval=True, use_kg_boost=True, use_calibration=True, use_reranker=True, use_verifier=True, record_initial_judge=True)),
    ]

    main_table: dict[str, dict[str, Any]] = {}
    all_records: dict[str, list[dict[str, Any]]] = {}
    for mname, kwargs in methods_spec:
        m, recs = evaluate_method(pipe, main_items, mname, noise_ratio=0.30, **kwargs)
        main_table[mname] = m
        all_records[mname] = recs
        print(
            f"  {mname:38s} | R@1={m['R@1']:.3f} R@3={m['R@3']:.3f} | Acc={m['overall_accuracy']*100:5.1f}% | "
            f"Hal={m['hallucination_rate']*100:5.1f}% | AbstF1={m['abstention_f1']*100:5.1f}% | "
            f"AnsFaith={m['answered_faithfulness']:.3f} | NRej={m['noise_rejection_rate']*100:5.1f}%",
            flush=True,
        )

    # Experiment 4A: Hard-Distractor Noise Ratio Sweep (0%, 30%, 50%)
    print("[Exp4A] Running hard-distractor noise sweep (0%, 30%, 50%)...", flush=True)
    noise_sweep: dict[str, dict[str, dict[str, Any]]] = {}
    sweep_methods = [methods_spec[1], methods_spec[4], methods_spec[5], methods_spec[6], methods_spec[7]]
    stress_no_ver_records: list[dict[str, Any]] = []
    for nr in (0.0, 0.3, 0.5):
        key = f"{int(nr*100)}%"
        noise_sweep[key] = {}
        for mname, kwargs in sweep_methods:
            m, recs = evaluate_method(pipe, sweep_items, mname, noise_ratio=nr, **kwargs)
            noise_sweep[key][mname] = m
            if nr == 0.5 and mname == "Vanilla Dense RAG":
                stress_no_ver_records = recs
        print(f"[Exp4A] Noise {key} sweep done.", flush=True)

    # Stress Regime + Equal-Compute Self-Correction Baselines (Kamoi et al., TACL 2024):
    # 1) Vanilla RAG at 50% noise: Direct (1x) vs Equal-Compute Blind Self-Correction (2x) vs NLI-Guided Correction (<=2x)
    # 2) High-Hallucination Native LLM (41% hal): Direct (1x) vs Equal-Compute Intrinsic Self-Correction (2x, no evidence)
    #    vs External-Evidence NLI-Guided Correction (testing genuine hallucination rescue!)
    print("[Stress] Running 50%-Noise Stress & Equal-Compute Self-Correction Baselines (Kamoi et al., TACL 2024)...", flush=True)
    stress_blind_metrics, _ = evaluate_method(
        pipe,
        sweep_items,
        "Vanilla RAG + 50% Noise + Equal-Compute Blind Self-Correction (2x LLM)",
        use_retrieval=True,
        use_kg_boost=False,
        use_calibration=False,
        use_reranker=False,
        use_verifier=False,
        equal_compute_resample=True,
        noise_ratio=0.50,
    )
    stress_with_ver_metrics, stress_with_ver_records = evaluate_method(
        pipe,
        sweep_items,
        "Vanilla RAG + 50% Noise + NLI Verifier (w/o Reranker)",
        use_retrieval=True,
        use_kg_boost=False,
        use_calibration=False,
        use_reranker=False,
        use_verifier=True,
        noise_ratio=0.50,
        record_initial_judge=True,
    )
    native_blind_metrics, _ = evaluate_method(
        pipe,
        sweep_items,
        "Native LLM + Equal-Compute Intrinsic Self-Correction (2x LLM, no verifier)",
        use_retrieval=False,
        use_kg_boost=False,
        use_calibration=False,
        use_reranker=False,
        use_verifier=False,
        equal_compute_resample=True,
        noise_ratio=0.0,
    )
    # High-hallucination rescue stream: start from real Native LLM drafts (high hallucination rate)
    # and apply our calibrated Dual-Head NLI Verifier against retrieved evidence to rescue real hallucinations!
    native_sweep_recs = [r for r in all_records["Native LLM"] if r["question_id"] in {it["question_id"] for it in sweep_items}]
    nli_rescue_total = nli_rescue_flagged = nli_rescue_adopted = nli_rescue_saved = 0
    nli_rescue_acc_before = nli_rescue_acc_after = nli_rescue_hal_before = nli_rescue_hal_after = 0
    item_by_qid = {it["question_id"]: it for it in sweep_items}
    for r in native_sweep_recs:
        it = item_by_qid[r["question_id"]]
        nli_rescue_total += 1
        j_bef = r["judge"]
        nli_rescue_acc_before += int(j_bef["correct"])
        nli_rescue_hal_before += int(j_bef["hallucinated"])
        # Retrieve evidence via real KG+Dense+Reranker to verify the unverified Native LLM draft
        cands_v = build_candidate_pool_for_question(pipe, it["question"], use_calibration=True, kg_boost=True, noise_ratio=0.30, seed=42)
        ranked_v, abstain_v = pipe.reranker.filter_and_rank(it["question"], cands_v, score_threshold=0.30, reject_threshold=0.20, top_k_keep=3)
        kept_v = [(c.doc_id, c.text) for c in ranked_v if c.kept]
        final_ans_r = r["final_answer"]
        if not j_bef["abstained"]:
            if abstain_v or not kept_v:
                nli_rescue_flagged += 1
                nli_rescue_adopted += 1
                final_ans_r = "证据不足，无法从现有学术图谱与检索证据中确认答案（经外部NLI核验拦截触发保守拒答）。"
            else:
                v_rep = pipe.verifier.verify_answer(r["final_answer"], kept_v)
                if v_rep.has_hallucination:
                    nli_rescue_flagged += 1
                    rev = pipe._generate_answer(it["question"], kept_v, use_llm=True, diagnostic_hint=v_rep.diagnostic_hint)
                    v_after = pipe.verifier.verify_answer(rev, kept_v)
                    if (v_after.is_abstention and v_rep.overall_score < 0.38) or (v_after.overall_score - v_rep.overall_score >= 0.03):
                        final_ans_r = rev
                        nli_rescue_adopted += 1
        gold_ev = f"Paper: {it['paper_title']}. {' '.join(it.get('evidence_sentences', []))}".strip()
        j_aft = judge_answer_llm(pipe, it["question"], it["reference_answer"], gold_ev, final_ans_r, bool(it["answerable"]))
        nli_rescue_acc_after += int(j_aft["correct"])
        nli_rescue_hal_after += int(j_aft["hallucinated"])
        if j_bef["hallucinated"] and not j_aft["hallucinated"]:
            nli_rescue_saved += 1

    stress_no_ver_metrics = noise_sweep["50%"]["Vanilla Dense RAG"]
    stress_regime_eval = {
        "regime": "50% Hard-Distractor Stress & Equal-Compute Self-Correction Benchmark (Kamoi et al., TACL 2024)",
        "n_items": len(sweep_items),
        "without_verifier": stress_no_ver_metrics,
        "equal_compute_blind_rag_50pct": stress_blind_metrics,
        "with_nli_verifier": stress_with_ver_metrics,
        "full_with_reranker_and_verifier": noise_sweep["50%"]["KGQA-Hybrid Full (+ NLI Verifier)"],
        "high_hallucination_native_stream": {
            "n_items": nli_rescue_total,
            "native_1x_acc": round(nli_rescue_acc_before / max(1, nli_rescue_total), 4),
            "native_1x_hal": round(nli_rescue_hal_before / max(1, nli_rescue_total), 4),
            "equal_compute_blind_2x_acc": native_blind_metrics["overall_accuracy"],
            "equal_compute_blind_2x_hal": native_blind_metrics["hallucination_rate"],
            "nli_guided_correction_acc": round(nli_rescue_acc_after / max(1, nli_rescue_total), 4),
            "nli_guided_correction_hal": round(nli_rescue_hal_after / max(1, nli_rescue_total), 4),
            "flagged_count": nli_rescue_flagged,
            "adopted_count": nli_rescue_adopted,
            "hallucinations_rescued": nli_rescue_saved,
        },
        "delta_with_verifier": {
            "overall_accuracy_delta": round(
                stress_with_ver_metrics["overall_accuracy"] - stress_no_ver_metrics["overall_accuracy"], 4
            ),
            "hallucination_rate_delta": round(
                stress_with_ver_metrics["hallucination_rate"] - stress_no_ver_metrics["hallucination_rate"], 4
            ),
            "answered_faithfulness_delta": round(
                stress_with_ver_metrics["answered_faithfulness"] - stress_no_ver_metrics["answered_faithfulness"], 4
            ),
            "self_corrections": stress_with_ver_metrics["self_corrections"],
            "corrections_adopted": stress_with_ver_metrics["corrections_adopted"],
            "hallucinations_rescued": stress_with_ver_metrics["hallucinations_rescued"],
        },
    }
    print(
        f"  [High-Hal Stream n={nli_rescue_total}] Native(1x) Acc={stress_regime_eval['high_hallucination_native_stream']['native_1x_acc']*100:.1f}% "
        f"Hal={stress_regime_eval['high_hallucination_native_stream']['native_1x_hal']*100:.1f}% | "
        f"Blind-2x Acc={native_blind_metrics['overall_accuracy']*100:.1f}% Hal={native_blind_metrics['hallucination_rate']*100:.1f}% | "
        f"NLI-Guided Acc={stress_regime_eval['high_hallucination_native_stream']['nli_guided_correction_acc']*100:.1f}% "
        f"Hal={stress_regime_eval['high_hallucination_native_stream']['nli_guided_correction_hal']*100:.1f}% "
        f"(Rescued={nli_rescue_saved})",
        flush=True,
    )

    # Experiment 4B: Rejection Threshold Sweep on Full framework (30% noise)
    print("[Exp4B] Running abstention threshold sweep...", flush=True)
    threshold_sweep: dict[str, dict[str, Any]] = {}
    for tau in (0.10, 0.20, 0.30, 0.45, 0.60, 0.75):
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
    print("[Exp4B] Threshold sweep done.", flush=True)

    # Real-Hallucination Verifier Benchmark (MiniCheck / LLM-AggreFact style)
    print("[Verifier-Real] Benchmarking Dual-Head Finetuned vs Zero-Shot Erlangshen NLI on real LLM outputs...", flush=True)
    real_eval_pool: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    source_buckets = [
        ("Native LLM", all_records["Native LLM"]),
        ("Vanilla Dense RAG (30% Noise)", all_records["Vanilla Dense RAG"]),
        ("Vanilla Dense RAG (50% Noise)", stress_no_ver_records),
    ]
    for src_name, recs in source_buckets:
        for r in recs:
            if r["judge"]["abstained"]:
                continue
            key = (r["question_id"], r["final_answer"].strip())
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            if r["answerable"] and r["gold_ev_text"]:
                evs = [("gold_ref", r["gold_ev_text"])]
            elif r["kept_evidences"]:
                evs = r["kept_evidences"]
            else:
                continue
            real_eval_pool.append(
                {
                    "source": src_name,
                    "question_id": r["question_id"],
                    "pred_answer": r["final_answer"],
                    "evidences": evs,
                    "hallucinated": bool(r["judge"]["hallucinated"]),
                }
            )

    zeroshot_verifier = FactualityVerifierService(
        checkpoint_or_model=cfg["verifier"]["model_name"],
        device=device,
        max_length=cfg["verifier"]["max_length"],
        entail_weight=cfg["verifier"]["entail_weight"],
        verify_threshold=cfg["verifier"]["verify_threshold"],
    )
    verifier_real_eval = {
        "protocol": "Evaluated on actual non-abstained LLM outputs from Native LLM & Vanilla Dense RAG (30%/50% noise) against LLM-as-a-Judge ground truth (positive class = hallucinated).",
        "dual_head_finetuned": evaluate_verifier_on_real_outputs(pipe.verifier, real_eval_pool),
        "zeroshot_erlangshen_nli": evaluate_verifier_on_real_outputs(zeroshot_verifier, real_eval_pool),
    }
    dh = verifier_real_eval["dual_head_finetuned"]
    zs = verifier_real_eval["zeroshot_erlangshen_nli"]
    print(
        f"  [Verifier-Real n={dh['n_samples']}, hal={dh['n_hallucinated']}] "
        f"Dual-Head Finetuned: P={dh['precision']:.3f} R={dh['recall']:.3f} F1={dh['f1']:.3f} BalAcc={dh['balanced_accuracy']:.3f} AUC={dh['roc_auc']:.3f} | "
        f"Zero-Shot NLI: P={zs['precision']:.3f} R={zs['recall']:.3f} F1={zs['f1']:.3f} BalAcc={zs['balanced_accuracy']:.3f} AUC={zs['roc_auc']:.3f}",
        flush=True,
    )

    # Extract notable case studies (hallucination rescued / self-correction adopted / abstention success)
    full_recs = all_records["KGQA-Hybrid Full (+ NLI Verifier)"]
    native_by_id = {r["question_id"]: r for r in all_records["Native LLM"]}
    case_studies = []
    for rec in stress_with_ver_records:
        if rec["correction_adopted"]:
            case_studies.append(
                {
                    "regime": "stress_50pct_noise_no_reranker",
                    "question_id": rec["question_id"],
                    "question": rec["question"],
                    "answerable": rec["answerable"],
                    "initial_answer": rec["initial_answer"],
                    "initial_hallucinated": (rec.get("initial_judge") or {}).get("hallucinated", False),
                    "final_answer": rec["final_answer"],
                    "final_hallucinated": rec["judge"]["hallucinated"],
                    "correction_adopted": True,
                    "faithfulness": rec["faithfulness"],
                }
            )
    for rec in full_recs:
        nat = native_by_id.get(rec["question_id"], {})
        if rec["correction_adopted"] or (not rec["answerable"] and rec["judge"]["abstained"] and nat.get("judge", {}).get("hallucinated")):
            case_studies.append(
                {
                    "regime": "main_30pct_noise",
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
            "oracle_kg_boost_removed": True,
            "hard_distractor_top_slot_injection": True,
            "fair_native_abstention_prompt": True,
        },
        "exp3_main_comparison": main_table,
        "exp4_noise_sweep": noise_sweep,
        "exp4_threshold_sweep": threshold_sweep,
        "stress_regime_eval": stress_regime_eval,
        "verifier_real_eval": verifier_real_eval,
        "case_studies": case_studies[:20],
    }

    out_path = resolve_path("outputs/exp3_4_hallucination.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp3&4] Saved results to {out_path}")


if __name__ == "__main__":
    main()
