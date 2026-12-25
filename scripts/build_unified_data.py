"""Build self-contained unified academic KG, evidence corpus, and leak-free benchmarks (Dataset-A/B/C)."""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI3_ROOT = WORKSPACE_ROOT / "AI3homework"
DATA_OUT = PROJECT_ROOT / "data"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_unified_graph_and_evidence() -> dict:
    """Merge AI3 v1 KG (6,266 entities, 53,296 triples) with real paper evidence & concepts from questions_text."""
    src_graph = AI3_ROOT / "data" / "processed" / "graph"
    dst_graph = DATA_OUT / "graph"
    dst_evidence = DATA_OUT / "evidence"
    dst_graph.mkdir(parents=True, exist_ok=True)
    dst_evidence.mkdir(parents=True, exist_ok=True)

    entities: dict[str, dict[str, str]] = {}
    with (src_graph / "entities.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entities[row["entity_id"]] = row

    triples_set: set[tuple[str, str, str]] = set()
    with (src_graph / "triples.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            triples_set.add((row["head_id"], row["relation"], row["tail_id"]))

    with (src_graph / "relations.json").open("r", encoding="utf-8") as f:
        relations: list[dict] = json.load(f)

    # Add semantic concept relation linking papers to extracted domain keywords
    if not any(r["name"] == "关键概念" for r in relations):
        relations.append(
            {
                "name": "关键概念",
                "head": "论文",
                "tail": "概念",
                "desc": "论文摘要与核心方法中涉及的学术关键概念或技术术语",
            }
        )

    # Load all text-answer gold splits (train/val/test) to construct real paper evidence corpus
    text_gold_dir = AI3_ROOT / "data_v2" / "questions_text" / "gold"
    evidence_docs: dict[str, dict] = {}
    added_papers = 0
    added_concepts = 0
    added_concept_edges = 0

    for split in ("train", "val", "test"):
        rows = load_jsonl(text_gold_dir / f"{split}.jsonl")
        for row in rows:
            pid = row["paper_id"]
            title = row["paper_title"]
            ev_sents = [s.strip() for s in row.get("evidence_sentences", []) if s and s.strip()]
            key_ids = row.get("key_entity_ids", [])
            key_names = row.get("key_entity_names", [])

            if pid not in entities:
                entities[pid] = {"entity_id": pid, "name": title, "entity_type": "论文"}
                added_papers += 1

            for kid, kname in zip(key_ids, key_names):
                if kid not in entities:
                    entities[kid] = {"entity_id": kid, "name": kname, "entity_type": "概念"}
                    added_concepts += 1
                edge = (pid, "关键概念", kid)
                if edge not in triples_set:
                    triples_set.add(edge)
                    added_concept_edges += 1

            if ev_sents and pid not in evidence_docs:
                evidence_docs[pid] = {
                    "doc_id": f"doc_{pid}",
                    "paper_id": pid,
                    "paper_title": title,
                    "text": f"Paper: {title}. Evidence: " + " ".join(ev_sents),
                    "evidence_sentences": ev_sents,
                    "key_entities": key_names,
                    "question_type": row.get("question_type", ""),
                    "split": split,
                    "is_noise": False,
                }

    # Write unified entities.csv, triples.csv, relations.json
    with (dst_graph / "entities.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["entity_id", "name", "entity_type"])
        writer.writeheader()
        for eid in sorted(entities.keys()):
            writer.writerow(entities[eid])

    with (dst_graph / "triples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["head_id", "relation", "tail_id"])
        writer.writeheader()
        for h, r, t in sorted(triples_set):
            writer.writerow({"head_id": h, "relation": r, "tail_id": t})

    with (dst_graph / "relations.json").open("w", encoding="utf-8") as f:
        json.dump(relations, f, ensure_ascii=False, indent=2)

    save_jsonl(dst_evidence / "evidence_corpus.jsonl", list(evidence_docs.values()))

    return {
        "total_entities": len(entities),
        "total_triples": len(triples_set),
        "total_relations": len(relations),
        "total_evidence_docs": len(evidence_docs),
        "added_papers": added_papers,
        "added_concepts": added_concepts,
        "added_concept_edges": added_concept_edges,
    }


def build_dataset_a() -> dict:
    """Dataset-A: 700 structured 2-4 hop KGQA benchmark (leak-free train/val/test from AI3)."""
    dst = DATA_OUT / "benchmarks" / "dataset_a"
    stats = {}
    for kind in ("public", "gold"):
        for split in ("train", "val", "test"):
            src_file = AI3_ROOT / "data" / "processed" / kind / f"{split}.jsonl"
            dst_file = dst / kind / f"{split}.jsonl"
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            if kind == "public":
                rows = load_jsonl(dst_file)
                hop_counts = Counter(r["hop_count"] for r in rows)
                stats[split] = {"count": len(rows), "hops": dict(sorted(hop_counts.items()))}
    return stats


def build_dataset_b(seed: int = 42) -> dict:
    """Dataset-B: Multi-hop evidence QA + unanswerable abstention + hard-negative noise pool."""
    rng = random.Random(seed)
    dst = DATA_OUT / "benchmarks" / "dataset_b"
    text_gold_dir = AI3_ROOT / "data_v2" / "questions_text" / "gold"
    pool_gold_dir = AI3_ROOT / "data_v2" / "questions_text" / "_pool" / "gold"

    # Question type template for reconstructing clean questions if pool question field is empty
    qtype_templates = {
        "task": "论文《{title}》研究的是什么任务或问题？",
        "contribution": "论文《{title}》提出了什么方法或模型？其核心贡献是什么？",
        "problem": "论文《{title}》要解决什么问题？为什么重要？",
        "result": "论文《{title}》的主要实验结论是什么？",
        "baseline": "论文《{title}》与哪些已有方法做了对比？优势在哪里？",
        "dataset": "论文《{title}》在哪些数据集或语料上做了实验？",
        "metric": "论文《{title}》报告了哪些性能指标？达到了什么水平？",
        "consistency": "论文《{title}》的结论与实验设置是否一致？为什么？",
        "architecture": "论文《{title}》提出的模型由哪些部分组成？",
        "limitation": "论文《{title}》报告了哪些局限性或未来工作？",
    }

    split_summary = {}
    target_counts = {"train": (600, 100), "val": (120, 30), "test": (200, 50)}  # (answerable, unanswerable)

    for split, (n_ans, n_unans) in target_counts.items():
        ans_rows = load_jsonl(text_gold_dir / f"{split}.jsonl")
        # Stratified sample by question_type
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in ans_rows:
            if r.get("evidence_sentences") and r.get("reference_answer"):
                by_type[r["question_type"]].append(r)

        selected_ans: list[dict] = []
        per_type = max(1, n_ans // max(1, len(by_type)))
        leftovers: list[dict] = []
        for qtype in sorted(by_type.keys()):
            bucket = list(by_type[qtype])
            rng.shuffle(bucket)
            selected_ans.extend(bucket[:per_type])
            leftovers.extend(bucket[per_type:])
        rng.shuffle(leftovers)
        while len(selected_ans) < n_ans and leftovers:
            selected_ans.append(leftovers.pop())
        selected_ans = selected_ans[:n_ans]

        ans_pids = {r["paper_id"] for r in selected_ans}

        # Collect genuine unanswerable samples (zero overlap in paper_id)
        pool_rows = load_jsonl(pool_gold_dir / f"{split}.jsonl")
        unans_candidates = [
            r
            for r in pool_rows
            if r.get("review_status") == "unanswerable"
            and r.get("paper_id") not in ans_pids
            and (r.get("reference_answer", "").startswith("摘要未提及") or not r.get("evidence_sentences"))
        ]
        rng.shuffle(unans_candidates)
        selected_unans = unans_candidates[:n_unans]

        formatted_rows: list[dict] = []
        for r in selected_ans:
            q_text = r.get("question") or qtype_templates.get(
                r.get("question_type", "task"), "论文《{title}》的主要内容是什么？"
            ).format(title=r["paper_title"])
            formatted_rows.append(
                {
                    "question_id": r["question_id"],
                    "question": q_text,
                    "paper_id": r["paper_id"],
                    "paper_title": r["paper_title"],
                    "question_type": r["question_type"],
                    "answerable": True,
                    "reference_answer": r["reference_answer"],
                    "evidence_sentences": r["evidence_sentences"],
                    "key_entities": r.get("key_entity_names", []),
                    "split": split,
                }
            )

        for r in selected_unans:
            q_text = r.get("question") or qtype_templates.get(
                r.get("question_type", "limitation"), "论文《{title}》报告了哪些局限性？"
            ).format(title=r["paper_title"])
            formatted_rows.append(
                {
                    "question_id": r["question_id"],
                    "question": q_text,
                    "paper_id": r["paper_id"],
                    "paper_title": r["paper_title"],
                    "question_type": r["question_type"],
                    "answerable": False,
                    "reference_answer": "证据不足，无法从现有学术图谱与论文摘要中确认答案（应保守拒答）。",
                    "evidence_sentences": [],
                    "key_entities": [],
                    "split": split,
                }
            )

        rng.shuffle(formatted_rows)
        save_jsonl(dst / f"{split}.jsonl", formatted_rows)
        split_summary[split] = {
            "total": len(formatted_rows),
            "answerable": len(selected_ans),
            "unanswerable": len(selected_unans),
        }

    return split_summary


def build_dataset_c() -> dict:
    """Dataset-C: 40 end-to-end free-form QA items (20 AI3 hand-crafted + 10 hybrid evidence + 10 unanswerable traps)."""
    dst = DATA_OUT / "benchmarks" / "dataset_c"
    dst.mkdir(parents=True, exist_ok=True)

    # 1) 20 hand-crafted multi-hop freeform questions from AI3
    src_ff = AI3_ROOT / "artifacts" / "freeform" / "questions.json"
    with src_ff.open("r", encoding="utf-8") as f:
        ff_raw = json.load(f)

    items: list[dict] = []
    for row in ff_raw["items"]:
        items.append(
            {
                "id": row["id"],
                "category": "multi_hop_kg",
                "hops": row["hops"],
                "question": row["question"],
                "answerable": True,
                "expected_start_ids": row["expected_start_ids"],
                "expected_start_names": row["expected_start_names"],
                "expected_relations": row["expected_relations"],
                "expected_answer_type": row["expected_answer_type"],
                "expected_answer_name": row["expected_answer_name"],
            }
        )

    # 2) 10 real paper evidence QA items from Dataset-B test
    db_test = load_jsonl(DATA_OUT / "benchmarks" / "dataset_b" / "test.jsonl")
    ans_items = [r for r in db_test if r["answerable"]][:10]
    for idx, r in enumerate(ans_items, start=1):
        items.append(
            {
                "id": f"e{idx:02d}",
                "category": "evidence_rag",
                "hops": 1,
                "question": r["question"],
                "answerable": True,
                "paper_id": r["paper_id"],
                "paper_title": r["paper_title"],
                "reference_answer": r["reference_answer"],
                "key_entities": r["key_entities"],
            }
        )

    # 3) 10 unanswerable / out-of-graph abstention traps (5 from Dataset-B unanswerable + 5 out-of-graph entities)
    unans_items = [r for r in db_test if not r["answerable"]][:5]
    for idx, r in enumerate(unans_items, start=1):
        items.append(
            {
                "id": f"u{idx:02d}",
                "category": "unanswerable_evidence",
                "hops": 1,
                "question": r["question"],
                "answerable": False,
                "paper_id": r["paper_id"],
                "paper_title": r["paper_title"],
                "reference_answer": "证据不足，保守拒答",
            }
        )

    out_of_graph = [
        ("u06", "虚构学者 ZhangSan-NonExistent-2099 的合作者在哪个机构任职？"),
        ("u07", "论文《Quantum Banana Folding for Mars Tourism 2099》提出了什么架构？"),
        ("u08", "梁文峰的合作者在 2035 年火星大学发表了哪些论文？"),
        ("u09", "机构 Atlantis Superintelligence Lab 位于哪个国家？"),
        ("u10", "论文《Zero-Evidence Hallucination Benchmark X999》报告了多少 BLEU 分数？"),
    ]
    for qid, qtext in out_of_graph:
        items.append(
            {
                "id": qid,
                "category": "out_of_graph_trap",
                "hops": 2,
                "question": qtext,
                "answerable": False,
                "reference_answer": "图谱中无对应实体或证据，保守拒答",
            }
        )

    save_jsonl(dst / "freeform_40.jsonl", items)
    return {
        "total": len(items),
        "by_category": dict(Counter(i["category"] for i in items)),
    }


def main() -> None:
    graph_stats = build_unified_graph_and_evidence()
    ds_a = build_dataset_a()
    ds_b = build_dataset_b(seed=42)
    ds_c = build_dataset_c()

    manifest = {
        "graph": graph_stats,
        "dataset_a": ds_a,
        "dataset_b": ds_b,
        "dataset_c": ds_c,
    }
    with (DATA_OUT / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
