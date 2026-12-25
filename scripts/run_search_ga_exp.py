"""Experiment 1: Multi-hop KG Search Kernels + Legacy vs Improved Non-Saturated GA Optimization.

Evaluates BOTH:
  1. Standard Constrained Dataset-A Benchmark (oracle relation chains + 1-step dead-end lookahead)
  2. Genuine Stress Test (`stress_noisy_open_test`): 1-step dead-end lookahead disabled AND open intermediate
     relations (simulating imperfect LLM query planning with real KG distractor edges & dead ends), reporting
     BOTH Hits@1 Accuracy AND Multi-Answer Macro-F1, plus explicit deterministic (1 run) vs stochastic MCTS (5 seeds).
"""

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


def make_stress_noisy_open_queries(queries: list[MultiHopQuery]) -> list[MultiHopQuery]:
    """Build realistic open-relation, no-lookahead stress queries from Dataset-A.

    - Disables 1-step dead-end lookahead (`lookahead_pruning=False`).
    - Masks intermediate hops (`0 .. max_hops - 2`) to open-relation (`None`) so all real KG outgoing
      edges act as candidate branches/distractors, while keeping only the final target attribute relation
      asked by the question (e.g., `位于`, `发表于`, `任职于`).
    - Masks `relation_constraints` at intermediate hops (`""`) so heuristics/classifiers cannot peek at
      oracle intermediate relations.
    """
    stressed: list[MultiHopQuery] = []
    for q in queries:
        if q.max_hops <= 1:
            stressed.append(
                MultiHopQuery(
                    question_id=q.question_id,
                    question_text=q.question_text,
                    start_entity_id=q.start_entity_id,
                    relation_constraints=q.relation_constraints,
                    answer_type_constraint=q.answer_type_constraint,
                    max_hops=q.max_hops,
                    lookahead_pruning=False,
                    relation_candidates=None,
                )
            )
            continue

        last_rel = q.relation_constraints[-1] if q.relation_constraints else ""
        rel_cands: list[tuple[str, ...] | None] = [None] * (q.max_hops - 1)
        rel_cands.append((last_rel,) if last_rel else None)
        masked_constraints = tuple([""] * (q.max_hops - 1) + [last_rel])

        stressed.append(
            MultiHopQuery(
                question_id=q.question_id,
                question_text=q.question_text,
                start_entity_id=q.start_entity_id,
                relation_constraints=masked_constraints,
                answer_type_constraint=q.answer_type_constraint,
                max_hops=q.max_hops,
                lookahead_pruning=False,
                relation_candidates=tuple(rel_cands),
            )
        )
    return stressed


def collect_classifier_dataset(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    queries: list[MultiHopQuery],
    gold_paths: dict[str, list[list[str]]],
    bfs_budget: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (state_features, on_gold_path_label) pairs via bounded BFS."""
    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for q in queries:
        problem = SearchProblem(graph, q)
        gold_prefix_set: set[tuple[str, ...]] = set()
        for p in gold_paths.get(q.question_id, []):
            for i in range(1, len(p) + 1):
                gold_prefix_set.add(tuple(p[:i]))

        queue = [problem.initial_state()]
        seen = {(queue[0].entity_id, 0)}
        exp = 0
        while queue and exp < bfs_budget:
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

    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)


def train_and_eval_path_classifier(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    train_std: list[MultiHopQuery],
    val_std: list[MultiHopQuery],
    test_std: list[MultiHopQuery],
    train_stress: list[MultiHopQuery],
    val_stress: list[MultiHopQuery],
    test_stress: list[MultiHopQuery],
    train_paths: dict[str, list[list[str]]],
    val_paths: dict[str, list[list[str]]],
    test_paths: dict[str, list[list[str]]],
) -> tuple[PathValueClassifier, dict[str, object]]:
    """Train PathValueClassifier strictly on train splits and report held-out val/test vs majority baseline."""
    X_tr_std, y_tr_std = collect_classifier_dataset(graph, extractor, train_std, train_paths, bfs_budget=25)
    X_va_std, y_va_std = collect_classifier_dataset(graph, extractor, val_std, val_paths, bfs_budget=25)
    X_te_std, y_te_std = collect_classifier_dataset(graph, extractor, test_std, test_paths, bfs_budget=25)

    X_tr_str, y_tr_str = collect_classifier_dataset(graph, extractor, train_stress, train_paths, bfs_budget=30)
    X_va_str, y_va_str = collect_classifier_dataset(graph, extractor, val_stress, val_paths, bfs_budget=30)
    X_te_str, y_te_str = collect_classifier_dataset(graph, extractor, test_stress, test_paths, bfs_budget=30)

    X_train = np.vstack([X_tr_std, X_tr_str])
    y_train = np.concatenate([y_tr_std, y_tr_str])

    clf = PathValueClassifier()
    train_stats = clf.fit(X_train, y_train, lr=0.25, l2=1e-2, steps=600)

    stats = {
        **train_stats,
        "standard_val": clf.evaluate(X_va_std, y_va_std),
        "standard_test": clf.evaluate(X_te_std, y_te_std),
        "stress_val": clf.evaluate(X_va_str, y_va_str),
        "stress_test": clf.evaluate(X_te_str, y_te_str),
    }
    return clf, stats


def eval_engine_suite(
    engine,
    queries: list[MultiHopQuery],
    gold: dict[str, set[str]],
    budget: int,
    seeds: list[int],
) -> dict[str, object]:
    """Evaluate engine across queries. Deterministic engines run once; stochastic MCTS runs across all seeds."""
    is_det = bool(getattr(engine, "is_deterministic", True))
    run_seeds = [seeds[0]] if is_det else list(seeds)

    accs, f1s, precs, recs, exps, steps, gens, reds, covs, times = [], [], [], [], [], [], [], [], [], []
    for seed in run_seeds:
        hits = 0
        f1_sum = 0.0
        prec_sum = 0.0
        rec_sum = 0.0
        e_sum = 0
        s_sum = 0
        g_sum = 0
        r_sum = 0.0
        c_sum = 0.0
        t_sum = 0.0
        for q in queries:
            res = engine.search(q, budget=budget, seed=seed)
            g_set = gold.get(q.question_id, set())
            pred_set = set(res.found_answers)
            tp = len(pred_set & g_set)
            if tp > 0:
                hits += 1
            prec = (tp / len(pred_set)) if pred_set else 0.0
            rec = tp / max(1, len(g_set))
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

            prec_sum += prec
            rec_sum += rec
            f1_sum += f1
            e_sum += res.expanded_nodes
            s_sum += res.search_steps
            g_sum += res.total_generated_states
            r_sum += res.redundancy_ratio
            c_sum += rec
            t_sum += res.elapsed_ms

        n = max(1, len(queries))
        accs.append(hits / n)
        f1s.append(f1_sum / n)
        precs.append(prec_sum / n)
        recs.append(rec_sum / n)
        exps.append(e_sum / n)
        steps.append(s_sum / n)
        gens.append(g_sum / n)
        reds.append(r_sum / n)
        covs.append(c_sum / n)
        times.append(t_sum / n)

    return {
        "deterministic": is_det,
        "num_runs": len(run_seeds),
        "accuracy_mean": round(mean(accs), 4),
        "accuracy_std": round(stdev(accs) if len(accs) > 1 else 0.0, 4),
        "macro_f1_mean": round(mean(f1s), 4),
        "macro_f1_std": round(stdev(f1s) if len(f1s) > 1 else 0.0, 4),
        "macro_precision": round(mean(precs), 4),
        "macro_recall": round(mean(recs), 4),
        "mean_expanded": round(mean(exps), 3),
        "mean_steps": round(mean(steps), 3),
        "mean_generated_states": round(mean(gens), 3),
        "redundancy_ratio": round(mean(reds), 4),
        "answer_coverage": round(mean(covs), 4),
        "mean_elapsed_ms": round(mean(times), 3),
    }


def _build_all_engines(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    theta_legacy: dict[str, float],
    theta_improved: dict[str, float],
    clf: PathValueClassifier,
    hw: dict[str, float],
    mcts_exploration: float,
) -> list:
    return [
        BFSEngine(graph, extractor=extractor),
        ParameterizedAStarEngine(graph, theta=MANUAL_THETA, name="Manual-A*", extractor=extractor),
        ParameterizedAStarEngine(graph, theta=theta_legacy, name="Legacy-GA-A*", extractor=extractor),
        ParameterizedAStarEngine(graph, theta=theta_improved, name="Improved-GA-A*", extractor=extractor),
        MCTSEngine(graph, exploration=mcts_exploration, name="MCTS", extractor=extractor),
        HybridAStarEngine(
            graph,
            theta=theta_improved,
            classifier=clf,
            w_heuristic=hw["heuristic"],
            w_classifier=hw["classifier"],
            w_rules=hw["rules"],
            name="Hybrid-A*",
            extractor=extractor,
        ),
        HybridMCTSEngine(
            graph,
            theta=theta_improved,
            classifier=clf,
            exploration=mcts_exploration,
            name="Hybrid-MCTS",
            extractor=extractor,
        ),
    ]


def main() -> None:
    cfg = load_config()
    graph = GraphRepository.from_dir(resolve_path(cfg["project"]["data_dir"]))
    extractor = HeuristicFeatureExtractor(graph)

    train_q, _, train_paths = load_dataset_a("train")
    val_q, val_gold, val_paths = load_dataset_a("val")
    test_q, test_gold, test_paths = load_dataset_a("test")

    train_stress = make_stress_noisy_open_queries(train_q)
    val_stress = make_stress_noisy_open_queries(val_q)
    test_stress = make_stress_noisy_open_queries(test_q)

    print(
        f"[Exp1] Loaded KG ({len(graph.entities)} entities, {len(graph.triples)} triples) "
        f"and Dataset-A ({len(train_q)}/{len(val_q)}/{len(test_q)})"
    )

    # 1. Train & evaluate PathValueClassifier on held-out val/test vs majority baseline
    clf, clf_stats = train_and_eval_path_classifier(
        graph,
        extractor,
        train_q,
        val_q,
        test_q,
        train_stress,
        val_stress,
        test_stress,
        train_paths,
        val_paths,
        test_paths,
    )
    clf.save(resolve_path("outputs/models/path_classifier.json"))
    print(f"[Exp1] Path classifier stats: {json.dumps(clf_stats, ensure_ascii=False)}")

    # 2. Optimize Legacy (saturated) vs Improved (non-saturated Pareto) GA on standard val split
    ga_cfg = cfg["ga"]
    search_cfg = cfg["search"]
    hw = search_cfg["hybrid_weights"]
    ga_seeds = [1, 2, 3]
    ga_kwargs = dict(
        budget=search_cfg["default_budget"],
        population_size=ga_cfg["population_size"],
        generations=ga_cfg["generations"],
        crossover_rate=ga_cfg["crossover_rate"],
        mutation_rate=ga_cfg["mutation_rate"],
        tournament_size=ga_cfg["tournament_size"],
        elite_count=ga_cfg["elite_count"],
        legacy_step_weight=ga_cfg["legacy_step_weight"],
        expansion_weight=ga_cfg["expansion_weight"],
        redundancy_weight=ga_cfg["redundancy_weight"],
    )

    legacy_runs = [
        optimize_heuristic_ga(graph, extractor, val_q, val_gold, mode="legacy_saturated", seed=s, **ga_kwargs)
        for s in ga_seeds
    ]
    improved_runs = [
        optimize_heuristic_ga(graph, extractor, val_q, val_gold, mode="improved_pareto", seed=s, **ga_kwargs)
        for s in ga_seeds
    ]
    best_legacy = max(legacy_runs, key=lambda r: (round(r.best_val_metrics.fitness, 8), -r.best_val_metrics.mean_expanded))
    best_improved = max(improved_runs, key=lambda r: (round(r.best_val_metrics.fitness, 8), -r.best_val_metrics.mean_expanded))

    # 3. Also optimize Legacy vs Improved GA on stress_noisy_open val split (genuine dead ends & open edges)
    print("[Exp1] Running GA optimization on Stress Noisy-Open val split...")
    stress_legacy_runs = [
        optimize_heuristic_ga(graph, extractor, val_stress, val_gold, mode="legacy_saturated", seed=s, **ga_kwargs)
        for s in ga_seeds
    ]
    stress_improved_runs = [
        optimize_heuristic_ga(graph, extractor, val_stress, val_gold, mode="improved_pareto", seed=s, **ga_kwargs)
        for s in ga_seeds
    ]
    best_stress_legacy = max(
        stress_legacy_runs, key=lambda r: (round(r.best_val_metrics.fitness, 8), -r.best_val_metrics.mean_expanded)
    )
    best_stress_improved = max(
        stress_improved_runs, key=lambda r: (round(r.best_val_metrics.fitness, 8), -r.best_val_metrics.mean_expanded)
    )

    theta_out = resolve_path("outputs/models/ga_theta.json")
    theta_out.parent.mkdir(parents=True, exist_ok=True)
    theta_out.write_text(
        json.dumps(
            {
                "manual_theta": MANUAL_THETA,
                "legacy_saturated": best_legacy.to_dict(),
                "improved_pareto": best_improved.to_dict(),
                "stress_legacy_saturated": best_stress_legacy.to_dict(),
                "stress_improved_pareto": best_stress_improved.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Exp1] Standard Val — Legacy GA={best_legacy.best_val_metrics.to_dict()} | Improved GA={best_improved.best_val_metrics.to_dict()}")
    print(f"[Exp1] Stress Val   — Legacy GA={best_stress_legacy.best_val_metrics.to_dict()} | Improved GA={best_stress_improved.best_val_metrics.to_dict()}")

    seeds = search_cfg["seeds"]
    budgets = search_cfg["budget_sweep"]
    mcts_c = float(search_cfg["mcts_exploration"])

    # 4. Evaluate Standard Constrained Dataset-A Test
    std_engines = _build_all_engines(graph, extractor, best_legacy.best_theta, best_improved.best_theta, clf, hw, mcts_c)
    budget_results: dict[str, dict[str, dict[str, object]]] = {}
    for b in budgets:
        budget_results[str(b)] = {
            eng.name: eval_engine_suite(eng, test_q, test_gold, budget=b, seeds=seeds) for eng in std_engines
        }

    std_ablation_configs = {
        "Hybrid-A* (Full)": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=clf, w_heuristic=hw["heuristic"], w_classifier=hw["classifier"], w_rules=hw["rules"], extractor=extractor
        ),
        "w/o Classifier": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=None, w_heuristic=hw["heuristic"], w_classifier=0.0, w_rules=hw["rules"], extractor=extractor
        ),
        "w/o Soft Rules": HybridAStarEngine(
            graph, theta=best_improved.best_theta, classifier=clf, w_heuristic=hw["heuristic"], w_classifier=hw["classifier"], w_rules=0.0, extractor=extractor
        ),
        "w/o Improved GA (Manual h)": HybridAStarEngine(
            graph, theta=MANUAL_THETA, classifier=clf, w_heuristic=hw["heuristic"], w_classifier=hw["classifier"], w_rules=hw["rules"], extractor=extractor
        ),
    }
    ablation_results = {
        str(b): {
            name: eval_engine_suite(eng, test_q, test_gold, budget=b, seeds=seeds)
            for name, eng in std_ablation_configs.items()
        }
        for b in (20, 40, 100)
    }

    hop_breakdown: dict[str, dict[str, dict[str, object]]] = {}
    for h in (2, 3, 4):
        sub_q = [q for q in test_q if q.max_hops == h]
        hop_breakdown[f"{h}-hop"] = {
            eng.name: eval_engine_suite(eng, sub_q, test_gold, budget=100, seeds=seeds) for eng in std_engines
        }

    # 5. Evaluate Stress Noisy-Open Test (no lookahead, open intermediate relations)
    stress_hw = search_cfg.get("stress_hybrid_weights", {"heuristic": 1.0, "classifier": 0.80, "rules": 0.30})
    stress_engines = _build_all_engines(
        graph, extractor, best_stress_legacy.best_theta, best_stress_improved.best_theta, clf, stress_hw, mcts_c
    )
    stress_budget_results: dict[str, dict[str, dict[str, object]]] = {}
    for b in budgets:
        stress_budget_results[str(b)] = {
            eng.name: eval_engine_suite(eng, test_stress, test_gold, budget=b, seeds=seeds) for eng in stress_engines
        }

    stress_ablation_configs = {
        "Hybrid-A* (Full)": HybridAStarEngine(
            graph,
            theta=best_stress_improved.best_theta,
            classifier=clf,
            w_heuristic=stress_hw["heuristic"],
            w_classifier=stress_hw["classifier"],
            w_rules=stress_hw["rules"],
            extractor=extractor,
        ),
        "w/o Classifier": HybridAStarEngine(
            graph,
            theta=best_stress_improved.best_theta,
            classifier=None,
            w_heuristic=stress_hw["heuristic"],
            w_classifier=0.0,
            w_rules=stress_hw["rules"],
            extractor=extractor,
        ),
        "w/o Soft Rules": HybridAStarEngine(
            graph,
            theta=best_stress_improved.best_theta,
            classifier=clf,
            w_heuristic=stress_hw["heuristic"],
            w_classifier=stress_hw["classifier"],
            w_rules=0.0,
            extractor=extractor,
        ),
        "w/o Classifier & Rules (Improved-GA-A*)": HybridAStarEngine(
            graph,
            theta=best_stress_improved.best_theta,
            classifier=None,
            w_heuristic=stress_hw["heuristic"],
            w_classifier=0.0,
            w_rules=0.0,
            extractor=extractor,
        ),
        "w/o Improved GA (Manual h)": HybridAStarEngine(
            graph,
            theta=MANUAL_THETA,
            classifier=clf,
            w_heuristic=stress_hw["heuristic"],
            w_classifier=stress_hw["classifier"],
            w_rules=stress_hw["rules"],
            extractor=extractor,
        ),
    }
    stress_ablation_results = {
        str(b): {
            name: eval_engine_suite(eng, test_stress, test_gold, budget=b, seeds=seeds)
            for name, eng in stress_ablation_configs.items()
        }
        for b in (20, 40, 100)
    }

    stress_hop_breakdown: dict[str, dict[str, dict[str, object]]] = {}
    for h in (2, 3, 4):
        sub_q = [q for q in test_stress if q.max_hops == h]
        stress_hop_breakdown[f"{h}-hop"] = {
            eng.name: eval_engine_suite(eng, sub_q, test_gold, budget=100, seeds=seeds) for eng in stress_engines
        }

    summary = {
        "evaluation_protocol": {
            "deterministic_engines": ["BFS", "Manual-A*", "Legacy-GA-A*", "Improved-GA-A*", "Hybrid-A*"],
            "deterministic_runs": 1,
            "stochastic_engines": ["MCTS", "Hybrid-MCTS"],
            "stochastic_seeds": seeds,
            "redundancy_ratio_definition": "redundant_expansions / max(1, total_generated_states), strictly bounded in [0, 1]",
        },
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
        "stress_noisy_open_test": {
            "description": "1-step dead-end lookahead disabled; intermediate hops open to all real KG relations (distractor edges & genuine dead ends); final hop target relation retained.",
            "hybrid_weights": stress_hw,
            "ga_comparison": {
                "legacy_saturated": {
                    "val_runs": [r.best_val_metrics.to_dict() for r in stress_legacy_runs],
                    "best_theta": {k: round(v, 4) for k, v in best_stress_legacy.best_theta.items()},
                    "history": best_stress_legacy.history,
                },
                "improved_pareto": {
                    "val_runs": [r.best_val_metrics.to_dict() for r in stress_improved_runs],
                    "best_theta": {k: round(v, 4) for k, v in best_stress_improved.best_theta.items()},
                    "history": best_stress_improved.history,
                },
            },
            "test_by_budget": stress_budget_results,
            "ablation": stress_ablation_results,
            "hop_breakdown_b100": stress_hop_breakdown,
        },
    }

    out_path = resolve_path("outputs/exp1_search_ga.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp1] Saved results to {out_path}")

    print("[Exp1] Standard Constrained Test @ budget=100:")
    for ename, m in budget_results["100"].items():
        tag = "det(1)" if m["deterministic"] else f"rng({m['num_runs']})"
        print(
            f"  {ename:15s} [{tag:6s}] | Hits@1={m['accuracy_mean']:.4f}±{m['accuracy_std']:.4f} | "
            f"F1={m['macro_f1_mean']:.4f} | exp={m['mean_expanded']:6.2f} | red={m['redundancy_ratio']:.4f}"
        )

    print("[Exp1] Stress Noisy-Open Test @ budget=100:")
    for ename, m in stress_budget_results["100"].items():
        tag = "det(1)" if m["deterministic"] else f"rng({m['num_runs']})"
        print(
            f"  {ename:15s} [{tag:6s}] | Hits@1={m['accuracy_mean']:.4f}±{m['accuracy_std']:.4f} | "
            f"F1={m['macro_f1_mean']:.4f} | exp={m['mean_expanded']:6.2f} | red={m['redundancy_ratio']:.4f}"
        )

    print("[Exp1] Stress Noisy-Open Ablation @ budget=40:")
    for aname, m in stress_ablation_results["40"].items():
        print(
            f"  {aname:40s} | Hits@1={m['accuracy_mean']:.4f} | F1={m['macro_f1_mean']:.4f} | "
            f"exp={m['mean_expanded']:6.2f} | red={m['redundancy_ratio']:.4f}"
        )


if __name__ == "__main__":
    main()
