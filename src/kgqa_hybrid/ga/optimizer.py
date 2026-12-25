"""Genetic Algorithm optimizer comparing legacy saturated fitness vs improved non-saturated Pareto fitness."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Literal

from kgqa_hybrid.graph.repository import GraphRepository
from kgqa_hybrid.search.engines import ParameterizedAStarEngine
from kgqa_hybrid.search.features import FEATURE_NAMES, HeuristicFeatureExtractor
from kgqa_hybrid.search.problem import MultiHopQuery

FitnessMode = Literal["legacy_saturated", "improved_pareto"]


@dataclass
class EvalMetrics:
    fitness: float
    accuracy: float
    mean_expanded: float
    mean_steps: float
    mean_redundancy: float

    def to_dict(self) -> dict[str, float]:
        return {
            "fitness": round(self.fitness, 5),
            "accuracy": round(self.accuracy, 4),
            "mean_expanded": round(self.mean_expanded, 3),
            "mean_steps": round(self.mean_steps, 3),
            "mean_redundancy": round(self.mean_redundancy, 4),
        }


@dataclass
class GARunResult:
    mode: FitnessMode
    seed: int
    best_theta: dict[str, float]
    best_val_metrics: EvalMetrics
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": self.seed,
            "best_theta": {k: round(v, 4) for k, v in self.best_theta.items()},
            "best_val_metrics": self.best_val_metrics.to_dict(),
            "history": self.history,
        }


def evaluate_theta(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    theta: dict[str, float],
    queries: list[MultiHopQuery],
    gold: dict[str, set[str]],
    budget: int = 100,
    mode: FitnessMode = "improved_pareto",
    legacy_step_weight: float = 0.2,
    expansion_weight: float = 0.22,
    redundancy_weight: float = 0.08,
) -> EvalMetrics:
    """Evaluate candidate theta on validation set under either legacy or improved Pareto fitness."""
    engine = ParameterizedAStarEngine(graph, theta=theta, name="GA-Eval", extractor=extractor)
    hits = 0
    total_exp = 0
    total_steps = 0
    total_red = 0.0

    for q in queries:
        res = engine.search(q, budget=budget, seed=0)
        g_set = gold.get(q.question_id, set())
        if any(ans in g_set for ans in res.found_answers):
            hits += 1
        total_exp += res.expanded_nodes
        total_steps += res.search_steps
        total_red += res.redundancy_ratio

    n = max(1, len(queries))
    acc = hits / n
    mean_exp = total_exp / n
    mean_steps = total_steps / n
    mean_red = total_red / n

    if mode == "legacy_saturated":
        # Reproduces HW3's saturated step penalty: saturates at 1.0 once mean_steps >= 4
        norm_steps = min(1.0, mean_steps / 4.0)
        fitness = acc - legacy_step_weight * norm_steps
    else:
        # Smooth, strictly monotonic non-saturated Pareto penalty on expansion & redundancy
        norm_exp = math.log1p(mean_exp) / math.log1p(max(1, budget))
        fitness = acc - expansion_weight * norm_exp - redundancy_weight * mean_red

    return EvalMetrics(
        fitness=fitness,
        accuracy=acc,
        mean_expanded=mean_exp,
        mean_steps=mean_steps,
        mean_redundancy=mean_red,
    )


def _random_theta(rng: random.Random) -> dict[str, float]:
    return {
        "remaining_hops": rng.uniform(-2.0, 20.0),
        "next_candidate_log": rng.uniform(-5.0, 10.0),
        "out_degree_log": rng.uniform(-5.0, 10.0),
        "in_degree_log": rng.uniform(-5.0, 5.0),
        "type_rarity": rng.uniform(-5.0, 5.0),
    }


def _crossover(a: dict[str, float], b: dict[str, float], rng: random.Random) -> dict[str, float]:
    child: dict[str, float] = {}
    for k in FEATURE_NAMES:
        alpha = rng.uniform(-0.2, 1.2)
        child[k] = max(-10.0, min(25.0, alpha * a[k] + (1.0 - alpha) * b[k]))
    return child


def _mutate(ind: dict[str, float], rng: random.Random, rate: float = 0.25) -> dict[str, float]:
    out = dict(ind)
    for k in FEATURE_NAMES:
        if rng.random() < rate:
            out[k] = max(-10.0, min(25.0, out[k] + rng.gauss(0.0, 1.5)))
    return out


def optimize_heuristic_ga(
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor,
    val_queries: list[MultiHopQuery],
    val_gold: dict[str, set[str]],
    budget: int = 100,
    mode: FitnessMode = "improved_pareto",
    seed: int = 42,
    population_size: int = 24,
    generations: int = 16,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.25,
    tournament_size: int = 3,
    elite_count: int = 2,
    legacy_step_weight: float = 0.2,
    expansion_weight: float = 0.22,
    redundancy_weight: float = 0.08,
) -> GARunResult:
    """Run GA optimization on validation set only (strictly isolating test set).

    Both legacy_saturated and improved_pareto modes use identical initialization,
    ranking, tournament selection, crossover, mutation, and elitism so the comparison
    isolates saturated vs non-saturated fitness design fairly.
    """
    rng = random.Random(seed)
    population = [_random_theta(rng) for _ in range(population_size)]
    history: list[dict[str, Any]] = []

    best_ind: dict[str, float] = population[0]
    best_eval: EvalMetrics | None = None

    for gen in range(generations):
        scored = [
            (
                ind,
                evaluate_theta(
                    graph,
                    extractor,
                    ind,
                    val_queries,
                    val_gold,
                    budget=budget,
                    mode=mode,
                    legacy_step_weight=legacy_step_weight,
                    expansion_weight=expansion_weight,
                    redundancy_weight=redundancy_weight,
                ),
            )
            for ind in population
        ]
        # Identical ranking rule across both modes (primary: fitness desc; secondary: fewer expanded nodes)
        scored.sort(key=lambda item: (round(item[1].fitness, 8), -item[1].mean_expanded), reverse=True)

        gen_best_ind, gen_best_eval = scored[0]
        if best_eval is None or (
            (round(gen_best_eval.fitness, 8), -gen_best_eval.mean_expanded)
            > (round(best_eval.fitness, 8), -best_eval.mean_expanded)
        ):
            best_ind = dict(gen_best_ind)
            best_eval = gen_best_eval

        history.append(
            {
                "generation": gen + 1,
                "best_fitness": round(gen_best_eval.fitness, 5),
                "mean_fitness": round(sum(s[1].fitness for s in scored) / len(scored), 5),
                "best_acc": round(gen_best_eval.accuracy, 4),
                "best_expanded": round(gen_best_eval.mean_expanded, 3),
            }
        )

        next_pop: list[dict[str, float]] = [dict(scored[i][0]) for i in range(min(elite_count, len(scored)))]
        while len(next_pop) < population_size:
            p1 = max(
                rng.sample(scored, k=min(tournament_size, len(scored))),
                key=lambda s: (round(s[1].fitness, 8), -s[1].mean_expanded),
            )[0]
            p2 = max(
                rng.sample(scored, k=min(tournament_size, len(scored))),
                key=lambda s: (round(s[1].fitness, 8), -s[1].mean_expanded),
            )[0]
            child = _crossover(p1, p2, rng) if rng.random() < crossover_rate else dict(p1)
            child = _mutate(child, rng, rate=mutation_rate)
            next_pop.append(child)
        population = next_pop

    assert best_eval is not None
    return GARunResult(
        mode=mode,
        seed=seed,
        best_theta=best_ind,
        best_val_metrics=best_eval,
        history=history,
    )
