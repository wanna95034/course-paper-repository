"""Experiment 1: Multi-hop KG Search Kernels + Legacy vs Improved Non-Saturated GA Optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.ga import optimize_heuristic_ga  # noqa: E402
from kgqa_hybrid.graph import GraphRepository  # noqa: E402
from kgqa_hybrid.search import (  # noqa: E402
    BFSEngine,
    HeuristicFeatureExtractor,
    HybridAStarEngine,
    HybridMCTSEngine,
    MCTSEngine,
    MultiHopQuery,
    ParameterizedAStarEngine,
    PathValueClassifier,
    SearchProblem,
)
from kgqa_hybrid.search.features import MANUAL_THETA  # noqa: E402


def load_dataset_a(split: str) -> tuple[list[MultiHopQuery], dict[str, set[str]], dict[str, list[list[str]]]]:
    base = resolve_path("data/benchmarks/dataset_a")
    pub_path = base / "public" / f"{split}.jsonl"
    gold_path = base / "gold" / f"{split}.jsonl"

    queries: list[MultiHopQuery] = []
    with pub_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(MultiHopQuery.from_dict(json.loads(line)))

    gold_ans: dict[str, set[str]] = {}
    gold_paths: dict[str, list[list[str]]] = {}
    with gold_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                gold_ans[row["question_id"]] = set(row["answer_entity_ids"])
                gold_paths[row["question_id"]] = row.get("evidence_paths", [])

    return queries, gold_ans, gold_paths


def train_path_classifier(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    train_queries: list[MultiHopQuery],
    train_paths: dict[str, list[list[str]]],
) -> tuple[PathValueClassifier, dict[str, float]]:
    """Train lightweight logistic path-value classifier on positive vs negative search frontier states."""
    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for q in train_queries:
        problem = SearchProblem(graph, q)
        gold_prefix_set: set[tuple[str, ...]] = set()
        for p in train_paths.get(q.question_id, []):
            for i in range(1, len(p) + 1):
                gold_prefix_set.add(tuple(p[:i]))

        # Collect frontier states via bounded BFS (budget=25)
        queue = [problem.initial_state()]
        seen = {(queue[0].entity_id, 0)}
        exp = 0
        while queue and exp < 25:
            st = queue.pop(0)
            if st.depth > 0:
                feat = PathValueClassifier.build_features(extractor, st, q)
                label = 1.0 if st.path_nodes in gold_prefix_set else 0.0
                X_list.append(feat)
                y_list.append(label)
            if problem.is_goal(st):
                continue
            exp += 1
            for _, nxt in problem.expand(st):
                key = (nxt.entity_id, nxt.depth)
                if key not in seen:
                    seen.add(key)
                    queue.append(nxt)

    clf = PathValueClassifier()
    stats = clf.fit(np.array(X_list), np.array(y_list))
    return clf, stats


def eval_engine_suite(
    engine,
    queries: list[MultiHopQuery],
    gold: dict[str, set[str]],
    budget: int,
    seeds: list[int],
) -> dict[str, float]:
    accs, exps, steps, reds, covs, times = [], [], [], [], [], []
    for seed in seeds:
        hits = 0
        e_sum = 0
        s_sum = 0
        r_sum = 0.0
        c_sum = 0.0
        t_sum = 0.0
        for q in queries:
            res = engine.search(q, budget=budget, seed=seed)
            g_set = gold.get(q.question_id, set())
            hit_count = sum(1 for a in set(res.found_answers) if a in g_set)
            if hit_count > 0:
                hits += 1
            e_sum += res.expanded_nodes
            s_sum += res.search_steps
            r_sum += res.redundancy_ratio
            c_sum += hit_count / max(1, len(g_set))
            t_sum += res.elapsed_ms

        n = max(1, len(queries))
        accs.append(hits / n)
        exps.append(e_sum / n)
        steps.append(s_sum / n)
        reds.append(r_sum / n)
        covs.append(c_sum / n)
        times.append(t_sum / n)

    return {
        "accuracy_mean": round(mean(accs), 4),
        "accuracy_std": round(stdev(accs) if len(accs) > 1 else 0.0, 4),
        "mean_expanded": round(mean(exps), 3),
        "mean_steps": round(mean(steps), 3),
        "redundancy_ratio": round(mean(reds), 4),
        "answer_coverage": round(mean(covs), 4),
        "mean_elapsed_ms": round(mean(times), 3),
    }


def main() -> None:
    cfg = load_config()
    graph = GraphRepository.from_dir(resolve_path(cfg["project"]["data_dir"]))
    extractor = HeuristicFeatureExtractor(graph)

    train_q, _, train_paths = load_dataset_a("train")
    val_q, val_gold, _ = load_dataset_a("val")
    test_q, test_gold, _ = load_dataset_a("test")

    print(f"[Exp1] Loaded KG ({len(graph.entities)} entities, {len(graph.triples)} triples) "
          f"and Dataset-A ({len(train_q)}/{len(val_q)}/{len(test_q)})")

    # 1. Train ML path-value classifier on train split only
    clf, clf_stats = train_path_classifier(graph, extractor, train_q, train_paths)
    clf.save(resolve_path("outputs/models/path_classifier.json"))
    print(f"[Exp1] Path classifier trained: {clf_stats}")

    # 2. Optimize Legacy (saturated) vs Improved (non-saturated Pareto) GA on val split only
    ga_cfg = cfg["ga"]
    ga_seeds = [1, 2, 3]
    legacy_runs = [
        optimize_heuristic_ga(
            graph,
            extractor,
            val_q,
            val_gold,
            budget=cfg["search"]["default_budget"],
            mode="legacy_saturated",
            seed=s,
            population_size=ga_cfg["population_size"],
            generations=ga_cfg["generations"],
        )
        for s in ga_seeds
    ]
    improved_runs = [
        optimize_heuristic_ga(
            graph,
            extractor,
            val_q,
            val_gold,
            budget=cfg["search"]["default_budget"],
            mode="improved_pareto",
            seed=s,
            population_size=ga_cfg["population_size"],
            generations=ga_cfg["generations"],
        )
        for s in ga_seeds
    ]

    best_legacy = max(legacy_runs, key=lambda r: r.best_val_metrics.fitness)
    best_improved = max(improved_runs, key=lambda r: r.best_val_metrics.fitness)

    theta_out = resolve_path("outputs/models/ga_theta.json")
    theta_out.parent.mkdir(parents=True, exist_ok=True)
    theta_out.write_text(
        json.dumps(
            {
                "manual_theta": MANUAL_THETA,
                "legacy_saturated": best_legacy.to_dict(),
                "improved_pareto": best_improved.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Exp1] Legacy GA val={best_legacy.best_val_metrics.to_dict()}")
    print(f"[Exp1] Improved GA val={best_improved.best_val_metrics.to_dict()}")

    # 3. Evaluate all 7 engines on strictly held-out test set across budgets
    engines = [
        BFSEngine(graph, extractor=extractor),
        ParameterizedAStarEngine(graph, theta=MANUAL_THETA, name="Manual-A*", extractor=extractor),
        ParameterizedAStarEngine(graph, theta=best_legacy.best_theta, name="Legacy-GA-A*", extractor=extractor),
        ParameterizedAStarEngine(graph, theta=best_improved.best_theta, name="Improved-GA-A*", extractor=extractor),
        MCTSEngine(graph, name="MCTS", extractor=extractor),
        HybridAStarEngine(
            graph,
            theta=best_improved.best_theta,
            classifier=clf,
            w_heuristic=1.0,
            w_classifier=0.35,
            w_rules=0.25,
            name="Hybrid-A*",
            extractor=extractor,
        ),
        HybridMCTSEngine(
            graph,
            theta=best_improved.best_theta,
            classifier=clf,
            name="Hybrid-MCTS",
            extractor=extractor,
        ),
    ]

    seeds = cfg["search"]["seeds"]
    budgets = cfg["search"]["budget_sweep"]
    budget_results: dict[str, dict[str, dict[str, float]]] = {}
    for b in budgets:
        b_key = str(b)
        budget_results[b_key] = {}
        for eng in engines:
            budget_results[b_key][eng.name] = eval_engine_suite(eng, test_q, test_gold, budget=b, seeds=seeds)

    # 4. Component ablation on Hybrid-A* (budget=40 and budget=100)
    ablation_configs = {
        "Hybrid-A* (Full)": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=clf, w_heuristic=1.0, w_classifier=0.35, w_rules=0.25, extractor=extractor
        ),
        "w/o Classifier": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=None, w_heuristic=1.0, w_classifier=0.0, w_rules=0.25, extractor=extractor
        ),
        "w/o Soft Rules": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=clf, w_heuristic=1.0, w_classifier=0.35, w_rules=0.0, extractor=extractor
        ),
        "w/o Improved GA (Manual h)": HybridAStarEngine(
            graph, theta=MANUAL_THETA, classifier=clf, w_heuristic=1.0, w_classifier=0.35, w_rules=0.25, extractor=extractor
        ),
    }
    ablation_results = {
        str(b): {
            name: eval_engine_suite(eng, test_q, test_gold, budget=b, seeds=seeds)
            for name, eng in ablation_configs.items()
        }
        for b in (20, 40, 100)
    }

    # 5. Per-hop breakdown at default budget=100
    hop_breakdown: dict[str, dict[str, dict[str, float]]] = {}
    for h in (2, 3, 4):
        sub_q = [q for q in test_q if q.max_hops == h]
        hop_breakdown[f"{h}-hop"] = {
            eng.name: eval_engine_suite(eng, sub_q, test_gold, budget=100, seeds=seeds) for eng in engines
        }

    summary = {
        "classifier": clf_stats,
        "ga_comparison": {
            "legacy_saturated": {
                "val_runs": [r.best_val_metrics.to_dict() for r in legacy_runs],
                "best_theta": {k: round(v, 4) for k, v in best_legacy.best_theta.items()},
                "history": best_legacy.history,
            },
            "improved_pareto": {
                "val_runs": [r.best_val_metrics.to_dict() for r in improved_runs],
                "best_theta": {k: round(v, 4) for k, v in best_improved.best_theta.items()},
                "history": best_improved.history,
            },
        },
        "test_by_budget": budget_results,
        "ablation": ablation_results,
        "hop_breakdown_b100": hop_breakdown,
    }

    out_path = resolve_path("outputs/exp1_search_ga.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp1] Saved results to {out_path}")
    print("[Exp1] Test @ budget=100:")
    for ename, metrics in budget_results["100"].items():
        print(f"  {ename:16s} | acc={metrics['accuracy_mean']:.4f} | exp={metrics['mean_expanded']:6.2f} | "
              f"steps={metrics['mean_steps']:6.2f} | red={metrics['redundancy_ratio']:.4f} | cov={metrics['answer_coverage']:.4f}")


if __name__ == "__main__":
    main()
