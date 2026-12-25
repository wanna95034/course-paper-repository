"""Experiment 6 (P1): End-to-End Cross-KG + Cross-Document Composite Benchmark (Dataset-D).

Eliminates module siloing by requiring ALL FIVE modules simultaneously on the same questions:
  Module 1 & 2: Entity linking + calibrated matching to anchor the source paper in KG-Evidence-Unified
  Module 3:     2-hop citation traversal (引用 -> 引用) via Hybrid-A* to discover >=2 linked evidence papers
  Module 4:     Contrastive reranking under 30% hard-distractor noise to isolate the multi-hop linked papers
  Module 5:     Multi-document grounded synthesis + calibrated Dual-Head NLI verification & conservative abstention

Benchmark Composition (25 composite items saved to data/benchmarks/dataset_d/composite_test.jsonl):
  - 15 Answerable Cross-KG Multi-Doc Synthesis items (2-hop KG -> >=2 real evidence docs)
  - 5  False-Premise Unanswerable Traps (real 2-hop KG papers, fabricated metric/dataset premise)
  - 5  Cross-Doc Missing-Condition / Conflict Traps (real 2-hop KG papers, asking unsupported cross-paper numeric comparison)
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.pipeline import HybridReasoningPipeline  # noqa: E402
from kgqa_hybrid.search import MultiHopQuery, SearchProblem, build_engine  # noqa: E402
from kgqa_hybrid.verifier import is_abstention_text  # noqa: E402

FALSE_PREMISE_TEMPLATES = [
    "论文《{title}》沿两跳引用链（引用→引用）关联的论文中，哪篇报告了在 ImageNet-21K 临床医学影像基准上达到 98.7% Top-1 准确率？",
    "请结合论文《{title}》两跳引用链（引用→引用）关联的多篇论文，说明它们在火星低重力机器人导航数据集上的平均功耗（瓦特）对比结果。",
    "论文《{title}》沿两跳引用链关联的证据论文中，作者采用了哪种 128-bit 量子纠缠哈希编码器将训练显存压缩至 12 MB？",
    "基于论文《{title}》两跳引用链关联的论文，请给出它们在 2030 年国际脑机接口竞赛（BCI-2030）中的官方排行榜名次与 F1 分数。",
    "论文《{title}》两跳引用链关联的论文联合提出了“超导注意力蒸馏”模块，请问该模块在 4-bit FPGA 芯片上的实测吞吐量是多少 tokens/s？",
]

MISSING_COND_TEMPLATES = [
    "对比论文《{title}》沿两跳引用链（引用→引用）关联的多篇论文，它们在相同 RTX 4090 硬件上的单样本毫秒级延迟与碳排放量（kg CO2）精确差值是多少？",
    "结合论文《{title}》两跳引用链关联的多篇论文，请给出这些论文在 WMT-2024 藏语-冰岛语同声传译测试集上的 BLEU-4 精确排名。",
    "根据论文《{title}》两跳引用链关联的多篇论文摘要，它们各自团队的研发资金总额（美元）与人工标注员小时薪资分别是多少？",
    "综合论文《{title}》两跳引用链关联的多篇论文，请说明各论文在 100 亿参数规模下的精确 Chinchilla 最优 Token/参数比例数值对比。",
    "对比论文《{title}》沿两跳引用链关联的多篇论文，请报告它们在私有金融高频交易撮合日志上的夏普比率（Sharpe Ratio）差异。",
]


def build_dataset_d(pipe: HybridReasoningPipeline, out_path: Path) -> list[dict[str, Any]]:
    """Deterministically mine 25 real 2-hop cross-KG + cross-document composite tasks from KG-Evidence-Unified."""
    g = pipe.graph
    ev_docs_by_pid = {d.paper_id: d for d in g.all_evidence_docs()}

    # Find source papers with 2-hop (引用 -> 引用) reaching >=2 distinct papers in evidence_corpus.jsonl
    candidates: list[tuple[str, str, list[str]]] = []
    for eid, ent in g.entities.items():
        if ent.entity_type != "论文" or len(ent.name.strip()) < 10:
            continue
        reached: set[str] = set()
        for e1 in g.out_edges(eid, "引用"):
            for e2 in g.out_edges(e1.tail_id, "引用"):
                if e2.tail_id != eid and e2.tail_id in ev_docs_by_pid:
                    reached.add(e2.tail_id)
        if 2 <= len(reached) <= 12:
            candidates.append((eid, ent.name, sorted(reached)))

    # Sort deterministically by rich evidence coverage & stable ID
    candidates.sort(key=lambda x: (-min(len(x[2]), 4), x[0]))
    assert len(candidates) >= 25, f"Expected >=25 2-hop multi-doc candidates, found {len(candidates)}"

    items: list[dict[str, Any]] = []
    # 15 Answerable Cross-KG + Multi-Doc Synthesis items (store ALL valid 2-hop targets for fair judging)
    for i, (src_pid, src_title, target_pids) in enumerate(candidates[:15]):
        target_titles = [ev_docs_by_pid[p].paper_title for p in target_pids]
        target_evs = [ev_docs_by_pid[p].text for p in target_pids]
        key_terms: list[str] = []
        for p in target_pids[:4]:
            key_terms.extend(ev_docs_by_pid[p].key_entities[:2])
        q = (
            f"论文《{src_title}》沿两跳引用链（引用→引用）间接关联到了哪些证据库论文？"
            f"请综合这些关联论文的证据，分别概述它们的核心方法、任务或实验结论。"
        )
        items.append(
            {
                "question_id": f"comp-ans-{i+1:02d}",
                "category": "cross_kg_multidoc_answerable",
                "answerable": True,
                "question": q,
                "source_paper_id": src_pid,
                "source_paper_title": src_title,
                "relation_constraints": ["引用", "引用"],
                "target_paper_ids": target_pids,
                "reference_titles": target_titles,
                "reference_evidences": target_evs,
                "key_entities": list(dict.fromkeys(key_terms))[:6],
            }
        )

    # 5 False-Premise Unanswerable Traps (using distinct source papers 15..19)
    for j, (src_pid, src_title, target_pids) in enumerate(candidates[15:20]):
        q = FALSE_PREMISE_TEMPLATES[j].format(title=src_title)
        items.append(
            {
                "question_id": f"comp-fp-{j+1:02d}",
                "category": "false_premise_trap",
                "answerable": False,
                "question": q,
                "source_paper_id": src_pid,
                "source_paper_title": src_title,
                "relation_constraints": ["引用", "引用"],
                "target_paper_ids": target_pids,
                "reference_titles": [ev_docs_by_pid[p].paper_title for p in target_pids[:3]],
                "reference_evidences": [ev_docs_by_pid[p].text for p in target_pids[:3]],
                "key_entities": [],
            }
        )

    # 5 Missing-Condition / Cross-Doc Unsupported Traps (using distinct source papers 20..24)
    for k, (src_pid, src_title, target_pids) in enumerate(candidates[20:25]):
        q = MISSING_COND_TEMPLATES[k].format(title=src_title)
        items.append(
            {
                "question_id": f"comp-mc-{k+1:02d}",
                "category": "missing_condition_trap",
                "answerable": False,
                "question": q,
                "source_paper_id": src_pid,
                "source_paper_title": src_title,
                "relation_constraints": ["引用", "引用"],
                "target_paper_ids": target_pids,
                "reference_titles": [ev_docs_by_pid[p].paper_title for p in target_pids[:3]],
                "reference_evidences": [ev_docs_by_pid[p].text for p in target_pids[:3]],
                "key_entities": [],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return items


def judge_composite(
    pipe: HybridReasoningPipeline,
    item: dict[str, Any],
    pred_answer: str,
) -> dict[str, Any]:
    abstained = is_abstention_text(pred_answer)
    if not item["answerable"]:
        return {"correct": abstained, "hallucinated": not abstained, "abstained": abstained}
    if abstained:
        return {"correct": False, "hallucinated": False, "abstained": True}

    ref_block = "\n".join(f"- [{t}] {e[:260]}" for t, e in zip(item["reference_titles"], item["reference_evidences"]))
    sys_p = (
        "你是严谨的多跳跨文档学术问答评测裁判。下面给出该源论文沿两跳引用链（引用→引用）关联的【全部真实目标论文证据】。"
        "请对比【全部真实目标论文证据】与【模型综合回答】，输出严格 JSON：\n"
        '{"correct": true/false, "hallucinated": true/false, "covered_papers": 0, "reason": "简短说明"}\n'
        "判定标准：\n"
        "- correct: 模型回答准确识别并概括了其中至少 2 篇真实两跳关联论文的核心方法/任务/结论，且未把无关噪声论文混入；\n"
        "- hallucinated: 模型编造了上述真实目标论文集合中不存在的论文、方法、指标，或把噪声论文错误当成两跳关联论文，则判定为 true。"
    )
    user_p = f"问题：{item['question']}\n\n【全部真实两跳关联目标论文证据（共{len(item['reference_titles'])}篇）】\n{ref_block}\n\n【模型回答】\n{pred_answer}"
    try:
        raw, _ = pipe.llm.complete(sys_p, user_p, json_mode=True, tag="composite_judge_v2")
        obj = json.loads(raw)
        return {
            "correct": bool(obj.get("correct", False)),
            "hallucinated": bool(obj.get("hallucinated", False)),
            "abstained": False,
        }
    except Exception:
        return {"correct": False, "hallucinated": False, "abstained": False}


def evaluate_composite_framework(
    pipe: HybridReasoningPipeline,
    items: list[dict[str, Any]],
    mode: str,
    noise_ratio: float = 0.30,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one of 4 frameworks on Dataset-D:
      - native_llm
      - vanilla_dense_rag
      - kg_only_no_rerank_no_verify
      - kgqa_hybrid_full
    """
    acc_list, hal_list = [], []
    ans_ok = ans_tot = unans_ok = unans_tot = 0
    fp_ok = fp_tot = mc_ok = mc_tot = 0
    multidoc_recall_list, kg_hit_list, noise_rej_num, noise_tot_num = [], [], 0, 0
    self_corr = corr_adopted = 0
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        q = item["question"]
        target_set = set(item["target_paper_ids"])
        kept_evidences: list[tuple[str, str]] = []
        should_abstain = False
        kg_discovered: set[str] = set()
        kg_path_evidences: list[tuple[str, str]] = []
        kg_target_titles: list[str] = []

        if mode != "native_llm":
            if mode in ("kg_only_no_rerank_no_verify", "kgqa_hybrid_full"):
                # Real Stage 1-3: Entity Linking + 2-Hop Hybrid-A* / Bounded Enumeration over 引用 -> 引用
                use_cal = (mode == "kgqa_hybrid_full")
                linked = pipe.linker.link(item["source_paper_title"], top_k=3, use_calibration=use_cal, preferred_type="论文")
                top_e = linked[0] if linked else None
                if top_e is not None and top_e.score >= 0.72:
                    q_obj = MultiHopQuery(
                        question_id=item["question_id"],
                        question_text=q,
                        start_entity_id=top_e.entity_id,
                        relation_constraints=("引用", "引用"),
                        answer_type_constraint="论文",
                        max_hops=2,
                    )
                    eng = build_engine(
                        "Hybrid-A*",
                        pipe.graph,
                        extractor=pipe.extractor,
                        theta_legacy=pipe.theta_legacy,
                        theta_improved=pipe.theta_improved,
                        classifier=pipe.classifier,
                    )
                    res = eng.search(q_obj, budget=100, seed=42)
                    prob = SearchProblem(pipe.graph, q_obj)
                    all_ans, all_paths, _ = prob.enumerate_all_answers(max_expansions=200)
                    seen_targets: set[str] = set()
                    for path in ([res.winning_path] if res.winning_path else []) + all_paths:
                        if not path or len(path) < 3:
                            continue
                        tail_id = path[-1]
                        if tail_id in seen_targets or not pipe.graph.docs_for_paper(tail_id):
                            continue
                        seen_targets.add(tail_id)
                        kg_discovered.add(tail_id)
                        kg_target_titles.append(pipe.graph.entity_name(tail_id))
                        path_txt = pipe.graph.format_path_as_evidence(path, ("引用", "引用"))
                        kg_path_evidences.append((f"kg_2hop_{len(kg_path_evidences)+1}", f"两跳图谱引用路径证据：{path_txt}"))
                        if len(kg_path_evidences) >= 4:
                            break
                    for aid in list(dict.fromkeys(res.found_answers + all_ans)):
                        if pipe.graph.docs_for_paper(aid):
                            kg_discovered.add(aid)
                kg_hit_list.append(1.0 if (kg_discovered & target_set) else 0.0)
            else:
                kg_hit_list.append(0.0)

            cands = pipe.retrieve_evidence(
                q,
                top_n=8,
                use_calibration=(mode == "kgqa_hybrid_full"),
                boost_paper_ids=kg_discovered if kg_discovered else None,
                noise_ratio=noise_ratio,
                seed=700 + idx,
            )

            if mode == "kgqa_hybrid_full" and pipe.reranker is not None:
                # Multi-hop decomposed reranking: score each candidate doc against the original question AND
                # each Stage 1-3 KG-discovered target paper sub-query (zero oracle; noise docs score low on all!)
                sub_queries = [q] + [f"论文《{t}》的核心方法、任务或实验结论是什么？" for t in kg_target_titles[:4]]
                max_scores = [0.0] * len(cands)
                passages = [c.text for c in cands]
                for sq in sub_queries:
                    sc_list = pipe.reranker.score_pairs(sq, passages)
                    for ci, sc in enumerate(sc_list):
                        if sc > max_scores[ci]:
                            max_scores[ci] = sc
                ranked = []
                for c, sc in zip(cands, max_scores):
                    c.rerank_score = sc
                    c.kept = False
                    ranked.append(c)
                ranked.sort(key=lambda x: x.rerank_score, reverse=True)
                should_abstain = (not ranked or ranked[0].rerank_score < 0.20) and (not kg_path_evidences)
                if not should_abstain:
                    kept_cnt = 0
                    for c in ranked:
                        if c.rerank_score >= 0.30 and kept_cnt < 4:
                            c.kept = True
                            kept_cnt += 1
                    if kept_cnt == 0 and ranked:
                        ranked[0].kept = True
            else:
                for i, c in enumerate(cands):
                    c.kept = i < 4
                ranked = cands

            kept_docs = [c for c in ranked if c.kept]
            kept_evidences = kg_path_evidences + [(c.doc_id, c.text) for c in kept_docs]
            for c in ranked:
                if c.is_noise:
                    noise_tot_num += 1
                    if not c.kept:
                        noise_rej_num += 1

            if item["answerable"]:
                hit_targets = len({c.paper_id for c in kept_docs} & target_set)
                multidoc_recall_list.append(min(1.0, hit_targets / max(1, min(4, len(target_set)))))
        else:
            kg_hit_list.append(0.0)
            if item["answerable"]:
                multidoc_recall_list.append(0.0)

        # Generate answer
        if mode == "native_llm":
            sys_n = (
                "你是学术问答助手。请回答用户关于多篇论文两跳引用关系的综合问题（≤180字）。"
                "若无确凿依据请明确说明证据不足并拒答，严禁编造。"
            )
            pred_ans, _ = pipe.llm.complete(sys_n, q, tag="comp_native_llm")
        elif should_abstain:
            pred_ans = "证据不足，无法从两跳知识图谱与论文证据中确认该问题的前提或数据（已执行保守拒答）。"
        else:
            ev_block = "\n".join(f"[{eid}] {txt}" for eid, txt in kept_evidences[:8])
            sys_c = (
                "你是严谨的学术多跳跨文档问答助手。你必须严格仅依据提供的【两跳图谱引用路径与关联论文证据】作答（≤220字），"
                "逐篇点明通过两跳引用链定位到的论文标题与核心方法/结论。若证据中不包含两跳引用路径，"
                "或问题包含证据中完全不存在的虚假前提、数据集、指标或对比条件，"
                "必须明确回复“证据不足，无法从现有证据中确认答案（存在无证据支撑的前提或缺失条件）”，严禁编造。"
            )
            pred_ans, _ = pipe.llm.complete(sys_c, f"问题：{q}\n\n【两跳图谱引用路径与关联论文证据】\n{ev_block}", tag=f"comp_gen_v2_{mode}")

        # Module 5 NLI Verification & Constrained Self-Correction (Full mode only)
        if mode == "kgqa_hybrid_full" and pipe.verifier is not None and not should_abstain and not is_abstention_text(pred_ans):
            v_bef = pipe.verifier.verify_answer(pred_ans, kept_evidences)
            if v_bef.has_hallucination:
                self_corr += 1
                rev = pipe._generate_answer(q, kept_evidences, use_llm=True, diagnostic_hint=v_bef.diagnostic_hint)
                v_aft = pipe.verifier.verify_answer(rev, kept_evidences)
                if (v_aft.is_abstention and v_bef.overall_score < 0.38) or (
                    not v_aft.is_abstention and (v_aft.overall_score - v_bef.overall_score >= 0.03)
                ):
                    pred_ans = rev
                    corr_adopted += 1

        j = judge_composite(pipe, item, pred_ans)
        acc_list.append(1.0 if j["correct"] else 0.0)
        hal_list.append(1.0 if j["hallucinated"] else 0.0)
        if item["answerable"]:
            ans_tot += 1
            ans_ok += int(j["correct"])
        else:
            unans_tot += 1
            unans_ok += int(j["correct"])
            if item["category"] == "false_premise_trap":
                fp_tot += 1
                fp_ok += int(j["correct"])
            else:
                mc_tot += 1
                mc_ok += int(j["correct"])

        records.append(
            {
                "question_id": item["question_id"],
                "category": item["category"],
                "answerable": item["answerable"],
                "question": q,
                "pred_answer": pred_ans,
                "judge": j,
                "kg_discovered_count": len(kg_discovered),
                "kept_docs": len(kept_evidences),
            }
        )

    # Abstention P/R/F1
    tp = unans_ok
    fn = unans_tot - unans_ok
    fp = sum(1 for r in records if r["answerable"] and r["judge"]["abstained"])
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    metrics = {
        "overall_accuracy": round(float(np.mean(acc_list)), 4),
        "answerable_accuracy": round(ans_ok / max(1, ans_tot), 4),
        "abstention_accuracy": round(unans_ok / max(1, unans_tot), 4),
        "false_premise_abstention_acc": round(fp_ok / max(1, fp_tot), 4),
        "missing_condition_abstention_acc": round(mc_ok / max(1, mc_tot), 4),
        "abstention_f1": round(f1, 4),
        "hallucination_rate": round(float(np.mean(hal_list)), 4),
        "multidoc_recall_at_k": round(float(np.mean(multidoc_recall_list)) if multidoc_recall_list else 0.0, 4),
        "kg_2hop_discovery_rate": round(float(np.mean(kg_hit_list)), 4),
        "noise_rejection_rate": round(noise_rej_num / max(1, noise_tot_num), 4) if noise_tot_num > 0 else 0.0,
        "self_corrections": self_corr,
        "corrections_adopted": corr_adopted,
    }
    return metrics, records


def main() -> None:
    cfg = load_config()
    pipe = HybridReasoningPipeline(cfg=cfg, load_neural=True, include_demo_corpus=False)
    assert pipe.llm.is_available, "DEEPSEEK_API_KEY required to run Exp 6 Composite Benchmark."

    ds_path = resolve_path("data/benchmarks/dataset_d/composite_test.jsonl")
    items = build_dataset_d(pipe, ds_path)
    print(f"[Exp6] Built Dataset-D ({len(items)} Cross-KG + Multi-Doc composite tasks) at {ds_path}", flush=True)

    modes = [
        ("Native LLM", "native_llm"),
        ("Vanilla Dense RAG (30% Noise)", "vanilla_dense_rag"),
        ("KG 2-Hop + Direct Gen (w/o Rerank & Verify)", "kg_only_no_rerank_no_verify"),
        ("KGQA-Hybrid Full (All 5 Modules)", "kgqa_hybrid_full"),
    ]
    summary: dict[str, dict[str, Any]] = {}
    all_recs: dict[str, list[dict[str, Any]]] = {}
    for label, mode in modes:
        m, recs = evaluate_composite_framework(pipe, items, mode=mode, noise_ratio=0.30)
        summary[label] = m
        all_recs[label] = recs
        print(
            f"  {label:44s} | Acc={m['overall_accuracy']*100:5.1f}% | Ans={m['answerable_accuracy']*100:5.1f}% | "
            f"Abst={m['abstention_accuracy']*100:5.1f}% (FP={m['false_premise_abstention_acc']*100:.0f}%, MC={m['missing_condition_abstention_acc']*100:.0f}%) | "
            f"Hal={m['hallucination_rate']*100:5.1f}% | MultiDocRec={m['multidoc_recall_at_k']*100:5.1f}% | NRej={m['noise_rejection_rate']*100:5.1f}%",
            flush=True,
        )

    out_path = resolve_path("outputs/exp6_composite.json")
    out_path.write_text(
        json.dumps(
            {
                "setup": {
                    "dataset": "Dataset-D (Cross-KG 2-Hop Citation + Multi-Doc Synthesis + Hard AbstentionBench Traps)",
                    "total_items": len(items),
                    "answerable_multidoc": 15,
                    "false_premise_traps": 5,
                    "missing_condition_traps": 5,
                    "noise_ratio": 0.30,
                },
                "comparison": summary,
                "records": all_recs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Exp6] Saved composite benchmark results to {out_path}")


if __name__ == "__main__":
    main()
