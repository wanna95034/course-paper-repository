"""Heuristic features, symbolic soft rules, and lightweight path-value classifier."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from kgqa_hybrid.graph.repository import GraphRepository
from kgqa_hybrid.search.problem import MultiHopQuery, SearchState

FEATURE_NAMES: tuple[str, ...] = (
    "remaining_hops",
    "next_candidate_log",
    "out_degree_log",
    "in_degree_log",
    "type_rarity",
)

MANUAL_THETA: dict[str, float] = {
    "remaining_hops": 2.0,
    "next_candidate_log": 0.6,
    "out_degree_log": 0.3,
    "in_degree_log": -0.2,
    "type_rarity": -0.3,
}


class HeuristicFeatureExtractor:
    """Precomputed graph normalization statistics for O(1) heuristic feature evaluation."""

    def __init__(self, graph: GraphRepository) -> None:
        self.graph = graph
        self._out_norm = math.log1p(max(1, graph.max_out_degree))
        self._in_norm = math.log1p(max(1, graph.max_in_degree))
        total_ent = max(1, len(graph.entities))
        rarities = {
            etype: -math.log(max(1, graph.type_count(etype)) / total_ent)
            for etype in graph.entity_types
        }
        max_r = max(rarities.values(), default=1.0) or 1.0
        self._type_rarity = {k: v / max_r for k, v in rarities.items()}

    def next_candidate_count(self, state: SearchState, query: MultiHopQuery) -> int:
        """Count legal outgoing edges visible to the search engine at the current hop (no oracle peeking)."""
        if state.depth >= query.max_hops:
            return 0
        if query.relation_candidates is not None and state.depth < len(query.relation_candidates):
            allowed = query.relation_candidates[state.depth]
            if allowed is None:
                return self.graph.out_degree(state.entity_id)
            return sum(len(self.graph.out_edges(state.entity_id, relation=r)) for r in allowed)
        if state.depth < len(query.relation_constraints) and query.relation_constraints[state.depth]:
            next_rel = query.relation_constraints[state.depth]
            return len(self.graph.out_edges(state.entity_id, relation=next_rel))
        return self.graph.out_degree(state.entity_id)

    def extract(self, state: SearchState, query: MultiHopQuery) -> dict[str, float]:
        max_hops = max(1, query.max_hops)
        remaining_hops = max(0.0, (max_hops - state.depth) / max_hops)

        next_cand = self.next_candidate_count(state, query)
        next_candidate_log = math.log1p(next_cand) / self._out_norm
        out_degree_log = math.log1p(self.graph.out_degree(state.entity_id)) / self._out_norm
        in_degree_log = math.log1p(self.graph.in_degree(state.entity_id)) / self._in_norm
        etype = self.graph.entity_type(state.entity_id)
        type_rarity = self._type_rarity.get(etype, 0.5)

        return {
            "remaining_hops": remaining_hops,
            "next_candidate_log": next_candidate_log,
            "out_degree_log": out_degree_log,
            "in_degree_log": in_degree_log,
            "type_rarity": type_rarity,
        }

    def vector(self, state: SearchState, query: MultiHopQuery) -> np.ndarray:
        feats = self.extract(state, query)
        return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)

    def soft_rule_penalty(self, state: SearchState, query: MultiHopQuery) -> float:
        """Symbolic soft rules penalizing dead ends, premature leaves, and high-fanout hub explosion."""
        penalty = 0.0
        out_deg = self.graph.out_degree(state.entity_id)
        next_cand = self.next_candidate_count(state, query)
        etype = self.graph.entity_type(state.entity_id)

        # Rule S0: Dead-end / premature leaf penalty before reaching max_hops
        if state.depth < query.max_hops and (next_cand == 0 or out_deg == 0):
            penalty += 0.65

        # Rule S1: High-degree hub damping (avoid premature expansion of mega-hubs unless near goal)
        if state.depth < query.max_hops and out_deg > 30:
            penalty += min(0.40, math.log1p(out_deg - 30) / self._out_norm)

        # Rule S2: Prefer tight constrained next-hop fanout (1..4 candidates)
        if state.depth < query.max_hops:
            if next_cand > 15:
                penalty += 0.22
            elif 1 <= next_cand <= 4:
                penalty -= 0.12

        # Rule S3: Penalize premature terminal answer-type leaves; reward valid non-dead-end progress
        if 0 < state.depth < query.max_hops:
            if query.answer_type_constraint and etype == query.answer_type_constraint and out_deg == 0:
                penalty += 0.30
            elif next_cand > 0:
                penalty -= 0.08 * (state.depth / max(1, query.max_hops))

        return max(0.0, min(1.0, 0.3 + penalty))


class PathValueClassifier:
    """Lightweight regularized logistic regression path-value estimator (supports JSON serialization)."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        dim = len(FEATURE_NAMES) + 8  # 5 heuristic + soft_rule_penalty + 7 non-oracle structural indicators
        self.weights = np.zeros(dim, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.mean = np.zeros(dim, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = np.ones(dim, dtype=np.float64) if std is None else np.asarray(std, dtype=np.float64)

    @staticmethod
    def build_features(
        extractor: HeuristicFeatureExtractor, state: SearchState, query: MultiHopQuery
    ) -> np.ndarray:
        base = extractor.vector(state, query)
        rule_p = extractor.soft_rule_penalty(state, query)
        next_cand = extractor.next_candidate_count(state, query)
        is_dead_end = 1.0 if (state.depth < query.max_hops and next_cand == 0) else 0.0
        depth_ratio = state.depth / max(1, query.max_hops)
        etype = extractor.graph.entity_type(state.entity_id)
        matches_ans_type = 1.0 if (query.answer_type_constraint and etype == query.answer_type_constraint) else 0.0
        out_edges = extractor.graph.out_edges(state.entity_id)
        rel_div = math.log1p(len({e.relation for e in out_edges})) / math.log1p(12)
        is_paper = 1.0 if etype == "论文" else 0.0
        is_researcher = 1.0 if etype == "研究者" else 0.0
        is_institution = 1.0 if etype == "机构" else 0.0
        extra = np.array(
            [rule_p, is_dead_end, depth_ratio, matches_ans_type, rel_div, is_paper, is_researcher, is_institution],
            dtype=np.float64,
        )
        return np.concatenate([base, extra])

    def predict_proba(self, x: np.ndarray) -> float:
        z = (x - self.mean) / np.maximum(self.std, 1e-6)
        logit = float(np.dot(z, self.weights) + self.bias)
        logit = max(-20.0, min(20.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if len(y_arr) == 0:
            return {
                "num_samples": 0,
                "accuracy": 0.0,
                "balanced_accuracy": 0.0,
                "auroc": 0.5,
                "majority_baseline": 0.0,
                "lift_over_majority": 0.0,
                "pos_rate": 0.0,
                "f1": 0.0,
            }
        Xn = (X_arr - self.mean) / np.maximum(self.std, 1e-6)
        probs = 1.0 / (1.0 + np.exp(-np.clip(Xn @ self.weights + self.bias, -20.0, 20.0)))
        preds = (probs >= 0.5).astype(np.float64)
        y_bin = (y_arr >= 0.5).astype(np.float64)
        acc = float((preds == y_bin).mean())
        pos_rate = float(y_bin.mean())
        maj = max(pos_rate, 1.0 - pos_rate)
        tp = float(((preds == 1.0) & (y_bin == 1.0)).sum())
        tn = float(((preds == 0.0) & (y_bin == 0.0)).sum())
        fp = float(((preds == 1.0) & (y_bin == 0.0)).sum())
        fn = float(((preds == 0.0) & (y_bin == 1.0)).sum())
        tpr = tp / max(1.0, tp + fn)
        tnr = tn / max(1.0, tn + fp)
        bal_acc = 0.5 * (tpr + tnr)
        prec = tp / max(1.0, tp + fp)
        rec = tpr
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Exact Mann-Whitney AUROC (rank-based, handles ties cleanly)
        n_pos = int((y_bin == 1.0).sum())
        n_neg = int((y_bin == 0.0).sum())
        if n_pos > 0 and n_neg > 0:
            order = np.argsort(probs)
            ranks = np.empty_like(order, dtype=np.float64)
            sorted_p = probs[order]
            i = 0
            while i < len(sorted_p):
                j = i + 1
                while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
                    j += 1
                avg_rank = 0.5 * (i + 1 + j)
                ranks[order[i:j]] = avg_rank
                i = j
            sum_pos_ranks = float(ranks[y_bin == 1.0].sum())
            auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        else:
            auroc = 0.5

        return {
            "num_samples": int(len(y_arr)),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "auroc": round(float(auroc), 4),
            "majority_baseline": round(maj, 4),
            "lift_over_majority": round(acc - maj, 4),
            "pos_rate": round(pos_rate, 4),
            "f1": round(f1, 4),
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.25,
        l2: float = 1e-2,
        steps: int = 600,
        class_balanced: bool = True,
    ) -> dict[str, float]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = np.maximum(X.std(axis=0), 1e-6)
        Xn = (X - self.mean) / self.std

        if class_balanced:
            pos_rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
            sample_w = np.where(y >= 0.5, 0.5 / pos_rate, 0.5 / (1.0 - pos_rate))
        else:
            sample_w = np.ones_like(y)
        w_sum = float(sample_w.sum())

        w = np.zeros(Xn.shape[1], dtype=np.float64)
        b = 0.0
        for _ in range(steps):
            logits = np.clip(Xn @ w + b, -20.0, 20.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            diff = (preds - y) * sample_w
            grad_w = (Xn.T @ diff) / w_sum + l2 * w
            grad_b = float(diff.sum()) / w_sum
            w -= lr * grad_w
            b -= lr * grad_b

        self.weights = w
        self.bias = b
        eval_stats = self.evaluate(X, y)
        return {
            "train_samples": eval_stats["num_samples"],
            "train_acc": eval_stats["accuracy"],
            "train_balanced_acc": eval_stats["balanced_accuracy"],
            "train_auroc": eval_stats["auroc"],
            "train_majority_baseline": eval_stats["majority_baseline"],
            "train_f1": eval_stats["f1"],
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PathValueClassifier":
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights=np.array(payload["weights"], dtype=np.float64),
            bias=float(payload["bias"]),
            mean=np.array(payload["mean"], dtype=np.float64),
            std=np.array(payload["std"], dtype=np.float64),
        )
