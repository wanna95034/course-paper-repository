"""Multi-hop KG search engines: BFS, Manual A*, GA-A*, MCTS, Hybrid-A*, Hybrid-MCTS."""

from __future__ import annotations

import heapq
import math
import random
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from kgqa_hybrid.graph.repository import GraphRepository
from kgqa_hybrid.search.features import (
    FEATURE_NAMES,
    MANUAL_THETA,
    HeuristicFeatureExtractor,
    PathValueClassifier,
)
from kgqa_hybrid.search.problem import MultiHopQuery, SearchProblem, SearchResult, SearchState

MAX_VIZ_NODES = 120


def _make_tree_node(
    node_uid: str,
    state: SearchState,
    graph: GraphRepository,
    status: str,
    score: float = 0.0,
) -> dict[str, Any]:
    return {
        "id": node_uid,
        "entity_id": state.entity_id,
        "label": graph.entity_name(state.entity_id),
        "entity_type": graph.entity_type(state.entity_id),
        "depth": state.depth,
        "status": status,
        "score": round(float(score), 4),
    }


def _mark_winning_tree(
    tree_nodes: list[dict[str, Any]],
    tree_edges: list[dict[str, Any]],
    winning_path: list[str],
) -> None:
    if not winning_path:
        return
    win_prefixes = {tuple(winning_path[: i + 1]) for i in range(len(winning_path))}
    node_path_map = {n["id"]: tuple(n["id"].split("|")) for n in tree_nodes}
    for node in tree_nodes:
        if node_path_map[node["id"]] in win_prefixes:
            node["status"] = "goal" if node["depth"] == len(winning_path) - 1 else "winning"
    for edge in tree_edges:
        if node_path_map.get(edge["target"]) in win_prefixes and node_path_map.get(edge["source"]) in win_prefixes:
            edge["on_winning_path"] = True


class SearchEngine(ABC):
    name: str
    is_deterministic: bool = True

    def __init__(self, graph: GraphRepository, extractor: HeuristicFeatureExtractor | None = None) -> None:
        self.graph = graph
        self.extractor = extractor or HeuristicFeatureExtractor(graph)

    @abstractmethod
    def search(self, query: MultiHopQuery, budget: int = 100, seed: int = 42) -> SearchResult:
        raise NotImplementedError


class BFSEngine(SearchEngine):
    name = "BFS"
    is_deterministic = True

    def search(self, query: MultiHopQuery, budget: int = 100, seed: int = 42) -> SearchResult:
        t0 = time.perf_counter()
        problem = SearchProblem(self.graph, query)
        root = problem.initial_state()
        queue: deque[SearchState] = deque([root])
        seen: set[tuple[str, int]] = {(root.entity_id, 0)}

        expanded = 0
        steps = 0
        redundant = 0
        total_generated = 0
        found_answers: list[str] = []
        winning_path: list[str] = []
        winning_relations: list[str] = []

        tree_nodes: list[dict[str, Any]] = [_make_tree_node("|".join(root.path_nodes), root, self.graph, "root")]
        tree_edges: list[dict[str, Any]] = []
        seen_viz = {tree_nodes[0]["id"]}

        while queue and expanded < budget:
            state = queue.popleft()
            steps += 1
            if problem.is_goal(state):
                found_answers.append(state.entity_id)
                winning_path = list(state.path_nodes)
                winning_relations = list(state.path_relations)
                break

            expanded += 1
            succs = problem.expand(state)
            if not succs:
                redundant += 1
                total_generated += 1
                continue

            src_uid = "|".join(state.path_nodes)
            for edge, nxt in succs:
                total_generated += 1
                key = (nxt.entity_id, nxt.depth)
                if key in seen:
                    redundant += 1
                    continue
                seen.add(key)
                queue.append(nxt)
                if len(tree_nodes) < MAX_VIZ_NODES:
                    dst_uid = "|".join(nxt.path_nodes)
                    if dst_uid not in seen_viz:
                        seen_viz.add(dst_uid)
                        tree_nodes.append(_make_tree_node(dst_uid, nxt, self.graph, "expanded"))
                        tree_edges.append(
                            {
                                "source": src_uid,
                                "target": dst_uid,
                                "relation": edge.relation,
                                "on_winning_path": False,
                            }
                        )

        _mark_winning_tree(tree_nodes, tree_edges, winning_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            engine_name=self.name,
            query_id=query.question_id,
            found_answers=found_answers,
            winning_path=winning_path,
            winning_relations=winning_relations,
            expanded_nodes=expanded,
            search_steps=steps,
            redundant_expansions=redundant,
            total_generated_states=total_generated,
            budget=budget,
            budget_exhausted=(not found_answers and expanded >= budget),
            elapsed_ms=elapsed_ms,
            tree_nodes=tree_nodes,
            tree_edges=tree_edges,
            abstained=(not found_answers),
            abstention_reason="" if found_answers else "预算内未找到合法多跳路径",
        )


class ParameterizedAStarEngine(SearchEngine):
    """A* engine driven by linear parameterized heuristic h_theta(s) = theta · phi(s)."""

    def __init__(
        self,
        graph: GraphRepository,
        theta: dict[str, float] | None = None,
        name: str = "Manual-A*",
        extractor: HeuristicFeatureExtractor | None = None,
    ) -> None:
        super().__init__(graph, extractor)
        self.theta = dict(MANUAL_THETA if theta is None else theta)
        self.name = name

    def heuristic(self, state: SearchState, query: MultiHopQuery) -> float:
        feats = self.extractor.extract(state, query)
        return sum(self.theta.get(k, 0.0) * feats[k] for k in FEATURE_NAMES)

    def priority(self, state: SearchState, query: MultiHopQuery) -> float:
        return float(state.depth) + self.heuristic(state, query)

    def search(self, query: MultiHopQuery, budget: int = 100, seed: int = 42) -> SearchResult:
        t0 = time.perf_counter()
        problem = SearchProblem(self.graph, query)
        root = problem.initial_state()

        counter = 0
        root_score = self.priority(root, query)
        frontier: list[tuple[float, int, SearchState]] = [(root_score, counter, root)]
        seen: set[tuple[str, int]] = {(root.entity_id, 0)}

        expanded = 0
        steps = 0
        redundant = 0
        total_generated = 0
        found_answers: list[str] = []
        winning_path: list[str] = []
        winning_relations: list[str] = []

        tree_nodes: list[dict[str, Any]] = [
            _make_tree_node("|".join(root.path_nodes), root, self.graph, "root", score=root_score)
        ]
        tree_edges: list[dict[str, Any]] = []
        seen_viz = {tree_nodes[0]["id"]}

        while frontier and expanded < budget:
            score, _, state = heapq.heappop(frontier)
            steps += 1
            if problem.is_goal(state):
                found_answers.append(state.entity_id)
                winning_path = list(state.path_nodes)
                winning_relations = list(state.path_relations)
                break

            expanded += 1
            succs = problem.expand(state)
            if not succs:
                redundant += 1
                total_generated += 1
                continue

            src_uid = "|".join(state.path_nodes)
            for edge, nxt in succs:
                total_generated += 1
                key = (nxt.entity_id, nxt.depth)
                if key in seen:
                    redundant += 1
                    continue
                seen.add(key)
                counter += 1
                nxt_score = self.priority(nxt, query)
                heapq.heappush(frontier, (nxt_score, counter, nxt))

                if len(tree_nodes) < MAX_VIZ_NODES:
                    dst_uid = "|".join(nxt.path_nodes)
                    if dst_uid not in seen_viz:
                        seen_viz.add(dst_uid)
                        tree_nodes.append(_make_tree_node(dst_uid, nxt, self.graph, "expanded", score=nxt_score))
                        tree_edges.append(
                            {
                                "source": src_uid,
                                "target": dst_uid,
                                "relation": edge.relation,
                                "on_winning_path": False,
                            }
                        )

        _mark_winning_tree(tree_nodes, tree_edges, winning_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            engine_name=self.name,
            query_id=query.question_id,
            found_answers=found_answers,
            winning_path=winning_path,
            winning_relations=winning_relations,
            expanded_nodes=expanded,
            search_steps=steps,
            redundant_expansions=redundant,
            total_generated_states=total_generated,
            budget=budget,
            budget_exhausted=(not found_answers and expanded >= budget),
            elapsed_ms=elapsed_ms,
            tree_nodes=tree_nodes,
            tree_edges=tree_edges,
            abstained=(not found_answers),
            abstention_reason="" if found_answers else "预算内未找到合法多跳路径",
        )


class HybridAStarEngine(ParameterizedAStarEngine):
    """Hybrid A* fusing GA heuristic + calibrated ML path-value classifier + symbolic soft rules."""

    def __init__(
        self,
        graph: GraphRepository,
        theta: dict[str, float] | None = None,
        classifier: PathValueClassifier | None = None,
        w_heuristic: float = 1.0,
        w_classifier: float = 0.35,
        w_rules: float = 0.25,
        name: str = "Hybrid-A*",
        extractor: HeuristicFeatureExtractor | None = None,
    ) -> None:
        super().__init__(graph, theta=theta, name=name, extractor=extractor)
        self.classifier = classifier
        self.w_heuristic = float(w_heuristic)
        self.w_classifier = float(w_classifier)
        self.w_rules = float(w_rules)

    def priority(self, state: SearchState, query: MultiHopQuery) -> float:
        h_val = self.heuristic(state, query)
        rule_pen = self.extractor.soft_rule_penalty(state, query)
        clf_pen = 0.0
        if self.classifier is not None and self.w_classifier > 0.0:
            x = PathValueClassifier.build_features(self.extractor, state, query)
            clf_pen = 1.0 - self.classifier.predict_proba(x)
        return float(state.depth) + self.w_heuristic * h_val + self.w_classifier * clf_pen + self.w_rules * rule_pen


@dataclass
class _MCTSNode:
    state: SearchState
    parent: "_MCTSNode | None" = None
    via_relation: str = ""
    children: list["_MCTSNode"] = field(default_factory=list)
    untried: list[tuple[str, SearchState]] | None = None
    visits: int = 0
    value_sum: float = 0.0
    prior: float = 0.5


class MCTSEngine(SearchEngine):
    """Monte Carlo Tree Search with UCB1 selection and bounded guided rollout."""

    is_deterministic = False

    def __init__(
        self,
        graph: GraphRepository,
        exploration: float = 1.414,
        name: str = "MCTS",
        extractor: HeuristicFeatureExtractor | None = None,
    ) -> None:
        super().__init__(graph, extractor)
        self.exploration = float(exploration)
        self.name = name

    def _prior_score(self, state: SearchState, query: MultiHopQuery) -> float:
        return 0.5

    def _ucb(self, child: _MCTSNode, parent_visits: int) -> float:
        if child.visits == 0:
            return float("inf")
        exploit = child.value_sum / child.visits
        explore = self.exploration * math.sqrt(math.log(max(1, parent_visits)) / child.visits)
        return exploit + explore

    def search(self, query: MultiHopQuery, budget: int = 100, seed: int = 42) -> SearchResult:
        t0 = time.perf_counter()
        rng = random.Random(seed)
        problem = SearchProblem(self.graph, query)
        root_state = problem.initial_state()
        root = _MCTSNode(state=root_state)

        expanded = 0
        steps = 0
        redundant = 0
        total_generated = 0
        seen_tree_states: set[tuple[str, int]] = {(root_state.entity_id, 0)}
        found_answers: list[str] = []
        seen_answers: set[str] = set()
        winning_path: list[str] = []
        winning_relations: list[str] = []

        tree_nodes: list[dict[str, Any]] = [
            _make_tree_node("|".join(root_state.path_nodes), root_state, self.graph, "root")
        ]
        tree_edges: list[dict[str, Any]] = []
        seen_viz = {tree_nodes[0]["id"]}

        max_steps = max(budget * 3, 24)
        while expanded < budget and steps < max_steps:
            node = root
            steps += 1

            # 1. Selection
            while node.untried is not None and not node.untried and node.children:
                node = max(node.children, key=lambda c: self._ucb(c, node.visits))

            # 2. Expansion
            if problem.is_goal(node.state):
                reward = 1.0
                if node.state.entity_id not in seen_answers:
                    seen_answers.add(node.state.entity_id)
                    found_answers.append(node.state.entity_id)
                    if not winning_path:
                        winning_path = list(node.state.path_nodes)
                        winning_relations = list(node.state.path_relations)
            else:
                if node.untried is None:
                    succs = problem.expand(node.state)
                    expanded += 1
                    if not succs:
                        redundant += 1
                        total_generated += 1
                        node.untried = []
                    else:
                        scored = [(edge.relation, nxt, self._prior_score(nxt, query)) for edge, nxt in succs]
                        scored.sort(key=lambda item: item[2], reverse=True)
                        total_generated += len(scored)
                        dedup_untried: list[tuple[str, SearchState]] = []
                        for rel, nxt, _ in scored:
                            key = (nxt.entity_id, nxt.depth)
                            if key in seen_tree_states:
                                redundant += 1
                                continue
                            seen_tree_states.add(key)
                            dedup_untried.append((rel, nxt))
                        node.untried = dedup_untried

                if node.untried:
                    rel, nxt_state = node.untried.pop(0)
                    prior = self._prior_score(nxt_state, query)
                    child = _MCTSNode(state=nxt_state, parent=node, via_relation=rel, prior=prior)
                    node.children.append(child)
                    node = child

                    if len(tree_nodes) < MAX_VIZ_NODES:
                        src_uid = "|".join(child.parent.state.path_nodes)
                        dst_uid = "|".join(nxt_state.path_nodes)
                        if dst_uid not in seen_viz:
                            seen_viz.add(dst_uid)
                            tree_nodes.append(_make_tree_node(dst_uid, nxt_state, self.graph, "expanded", score=prior))
                            tree_edges.append(
                                {
                                    "source": src_uid,
                                    "target": dst_uid,
                                    "relation": rel,
                                    "on_winning_path": False,
                                }
                            )

                # 3. Rollout simulation
                cur = node.state
                reward = 0.0
                while not problem.is_goal(cur) and cur.depth < query.max_hops:
                    succs = problem.expand(cur)
                    if not succs:
                        break
                    _, cur = rng.choice(succs)
                if problem.is_goal(cur):
                    reward = 1.0
                    if cur.entity_id not in seen_answers:
                        seen_answers.add(cur.entity_id)
                        found_answers.append(cur.entity_id)
                        if not winning_path:
                            winning_path = list(cur.path_nodes)
                            winning_relations = list(cur.path_relations)
                else:
                    reward = 0.1 * (cur.depth / max(1, query.max_hops))

            # 4. Backpropagation
            back: _MCTSNode | None = node
            while back is not None:
                back.visits += 1
                back.value_sum += reward
                back = back.parent

            # Keep exploring up to min(budget, max(12, max_hops*4)) after first hit for multi-answer coverage
            if found_answers and (
                expanded >= min(budget, max(12, query.max_hops * 4))
                or steps >= min(budget, max(18, query.max_hops * 6))
            ):
                break

        _mark_winning_tree(tree_nodes, tree_edges, winning_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            engine_name=self.name,
            query_id=query.question_id,
            found_answers=found_answers,
            winning_path=winning_path,
            winning_relations=winning_relations,
            expanded_nodes=expanded,
            search_steps=steps,
            redundant_expansions=redundant,
            total_generated_states=total_generated,
            budget=budget,
            budget_exhausted=(not found_answers and expanded >= budget),
            elapsed_ms=elapsed_ms,
            tree_nodes=tree_nodes,
            tree_edges=tree_edges,
            abstained=(not found_answers),
            abstention_reason="" if found_answers else "MCTS 预算内未找到合法多跳路径",
        )


class HybridMCTSEngine(MCTSEngine):
    """MCTS with PUCT-style prior driven by GA heuristic + calibrated classifier + soft rules."""

    def __init__(
        self,
        graph: GraphRepository,
        theta: dict[str, float] | None = None,
        classifier: PathValueClassifier | None = None,
        exploration: float = 1.414,
        name: str = "Hybrid-MCTS",
        extractor: HeuristicFeatureExtractor | None = None,
    ) -> None:
        super().__init__(graph, exploration=exploration, name=name, extractor=extractor)
        self.theta = dict(MANUAL_THETA if theta is None else theta)
        self.classifier = classifier

    def _prior_score(self, state: SearchState, query: MultiHopQuery) -> float:
        feats = self.extractor.extract(state, query)
        h_cost = sum(self.theta.get(k, 0.0) * feats[k] for k in FEATURE_NAMES)
        h_prob = 1.0 / (1.0 + math.exp(max(-10.0, min(10.0, h_cost * 0.25))))
        rule_good = 1.0 - self.extractor.soft_rule_penalty(state, query)
        clf_prob = 0.5
        if self.classifier is not None:
            clf_prob = self.classifier.predict_proba(PathValueClassifier.build_features(self.extractor, state, query))
        return 0.5 * h_prob + 0.3 * clf_prob + 0.2 * rule_good

    def _ucb(self, child: _MCTSNode, parent_visits: int) -> float:
        exploit = (child.value_sum / child.visits) if child.visits > 0 else 0.0
        explore = self.exploration * child.prior * math.sqrt(max(1, parent_visits)) / (1 + child.visits)
        return exploit + explore


def build_engine(
    engine_name: str,
    graph: GraphRepository,
    extractor: HeuristicFeatureExtractor | None = None,
    theta_legacy: dict[str, float] | None = None,
    theta_improved: dict[str, float] | None = None,
    classifier: PathValueClassifier | None = None,
) -> SearchEngine:
    key = engine_name.lower().strip()
    ext = extractor or HeuristicFeatureExtractor(graph)
    if key == "bfs":
        return BFSEngine(graph, extractor=ext)
    if key in ("manual-a*", "manual_astar", "astar"):
        return ParameterizedAStarEngine(graph, theta=MANUAL_THETA, name="Manual-A*", extractor=ext)
    if key in ("legacy-ga-a*", "legacy_ga_astar"):
        return ParameterizedAStarEngine(graph, theta=theta_legacy or MANUAL_THETA, name="Legacy-GA-A*", extractor=ext)
    if key in ("improved-ga-a*", "ga-a*", "ga_astar", "improved_ga_astar"):
        return ParameterizedAStarEngine(graph, theta=theta_improved or MANUAL_THETA, name="Improved-GA-A*", extractor=ext)
    if key == "mcts":
        return MCTSEngine(graph, name="MCTS", extractor=ext)
    if key in ("hybrid-a*", "hybrid_astar"):
        return HybridAStarEngine(
            graph,
            theta=theta_improved or MANUAL_THETA,
            classifier=classifier,
            name="Hybrid-A*",
            extractor=ext,
        )
    if key in ("hybrid-mcts", "hybrid_mcts"):
        return HybridMCTSEngine(
            graph,
            theta=theta_improved or MANUAL_THETA,
            classifier=classifier,
            name="Hybrid-MCTS",
            extractor=ext,
        )
    raise ValueError(f"Unknown search engine: {engine_name}")
