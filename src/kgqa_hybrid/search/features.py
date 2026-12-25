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

    def extract(self, state: SearchState, query: MultiHopQuery) -> dict[str, float]:
        max_hops = max(1, query.max_hops)
        remaining_hops = max(0.0, (max_hops - state.depth) / max_hops)

        if state.depth < len(query.relation_constraints):
            next_rel = query.relation_constraints[state.depth]
            next_cand = len(self.graph.out_edges(state.entity_id, relation=next_rel))
        else:
            next_cand = 0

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
        """Symbolic soft rules penalizing high-fanout hub explosion and unbalanced branches."""
        penalty = 0.0
        out_deg = self.graph.out_degree(state.entity_id)
        # Rule S1: High-degree hub damping (avoid premature expansion of mega-hubs unless near goal)
        if state.depth < query.max_hops and out_deg > 40:
            penalty += min(0.5, math.log1p(out_deg - 40) / self._out_norm)
        # Rule S2: Prefer tight constrained next-hop fanout (1..5 candidates)
        if state.depth < len(query.relation_constraints):
            req = query.relation_constraints[state.depth]
            cand = len(self.graph.out_edges(state.entity_id, relation=req))
            if cand > 15:
                penalty += 0.25
            elif 1 <= cand <= 3:
                penalty -= 0.10
        # Rule S3: Reward deeper valid progress under tight budget
        if state.depth > 0:
            penalty -= 0.05 * (state.depth / max(1, query.max_hops))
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
        dim = len(FEATURE_NAMES) + 1  # 5 heuristic features + soft_rule_penalty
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
        return np.append(base, rule_p)

    def predict_proba(self, x: np.ndarray) -> float:
        z = (x - self.mean) / np.maximum(self.std, 1e-6)
        logit = float(np.dot(z, self.weights) + self.bias)
        logit = max(-20.0, min(20.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def fit(self, X: np.ndarray, y: np.ndarray, lr: float = 0.2, l2: float = 1e-2, steps: int = 400) -> dict[str, float]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = np.maximum(X.std(axis=0), 1e-6)
        Xn = (X - self.mean) / self.std

        w = np.zeros(Xn.shape[1], dtype=np.float64)
        b = 0.0
        n = max(1, len(y))
        for _ in range(steps):
            logits = np.clip(Xn @ w + b, -20.0, 20.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            diff = preds - y
            grad_w = (Xn.T @ diff) / n + l2 * w
            grad_b = float(diff.mean())
            w -= lr * grad_w
            b -= lr * grad_b

        self.weights = w
        self.bias = b
        probs = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -20.0, 20.0)))
        acc = float(((probs >= 0.5) == (y >= 0.5)).mean())
        return {"train_samples": int(n), "train_acc": round(acc, 4)}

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
