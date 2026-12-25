"""State-space formulation of multi-hop knowledge graph QA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgqa_hybrid.graph.repository import Edge, GraphRepository


@dataclass(frozen=True, slots=True)
class MultiHopQuery:
    question_id: str
    question_text: str
    start_entity_id: str
    relation_constraints: tuple[str, ...]
    answer_type_constraint: str | None
    max_hops: int
    lookahead_pruning: bool = True
    relation_candidates: tuple[tuple[str, ...] | None, ...] | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "MultiHopQuery":
        rels = tuple(row.get("relation_constraints", ()))
        raw_cands = row.get("relation_candidates")
        rel_cands: tuple[tuple[str, ...] | None, ...] | None = None
        if raw_cands is not None:
            rel_cands = tuple(None if c is None else tuple(c) for c in raw_cands)
        return cls(
            question_id=str(row["question_id"]),
            question_text=str(row.get("question_text", "")),
            start_entity_id=str(row["start_entity_id"]),
            relation_constraints=rels,
            answer_type_constraint=row.get("answer_type_constraint"),
            max_hops=int(row.get("max_hops", len(rels))),
            lookahead_pruning=bool(row.get("lookahead_pruning", True)),
            relation_candidates=rel_cands,
        )


@dataclass(frozen=True, slots=True)
class SearchState:
    entity_id: str
    depth: int
    path_nodes: tuple[str, ...]
    path_relations: tuple[str, ...]


@dataclass
class SearchResult:
    engine_name: str
    query_id: str
    found_answers: list[str]
    winning_path: list[str]
    winning_relations: list[str]
    expanded_nodes: int
    search_steps: int
    redundant_expansions: int
    budget: int
    budget_exhausted: bool
    elapsed_ms: float
    total_generated_states: int = 0
    tree_nodes: list[dict[str, Any]] = field(default_factory=list)
    tree_edges: list[dict[str, Any]] = field(default_factory=list)
    abstained: bool = False
    abstention_reason: str = ""

    @property
    def success(self) -> bool:
        return len(self.found_answers) > 0

    @property
    def redundancy_ratio(self) -> float:
        denom = (
            self.total_generated_states
            if self.total_generated_states > 0
            else max(1, self.expanded_nodes + self.redundant_expansions)
        )
        return min(1.0, self.redundant_expansions / max(1, denom))

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_name": self.engine_name,
            "query_id": self.query_id,
            "found_answers": self.found_answers,
            "winning_path": self.winning_path,
            "winning_relations": self.winning_relations,
            "expanded_nodes": self.expanded_nodes,
            "search_steps": self.search_steps,
            "redundant_expansions": self.redundant_expansions,
            "total_generated_states": self.total_generated_states,
            "redundancy_ratio": round(self.redundancy_ratio, 4),
            "budget": self.budget,
            "budget_exhausted": self.budget_exhausted,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "tree_nodes": self.tree_nodes,
            "tree_edges": self.tree_edges,
        }


class SearchProblem:
    """Transition rules and symbolic hard constraints for multi-hop KG search."""

    def __init__(self, graph: GraphRepository, query: MultiHopQuery) -> None:
        self.graph = graph
        self.query = query

    def initial_state(self) -> SearchState:
        return SearchState(
            entity_id=self.query.start_entity_id,
            depth=0,
            path_nodes=(self.query.start_entity_id,),
            path_relations=(),
        )

    def is_goal(self, state: SearchState) -> bool:
        if state.depth != self.query.max_hops:
            return False
        if self.query.answer_type_constraint:
            return self.graph.entity_type(state.entity_id) == self.query.answer_type_constraint
        return True

    def expand(self, state: SearchState) -> list[tuple[Edge, SearchState]]:
        """Generate legal successor states under relation & symbolic hard rules."""
        if state.depth >= self.query.max_hops:
            return []

        if self.query.relation_candidates is not None and state.depth < len(self.query.relation_candidates):
            allowed = self.query.relation_candidates[state.depth]
            if allowed is None:
                edges = self.graph.out_edges(state.entity_id, relation=None)
            else:
                allowed_set = set(allowed)
                edges = [e for e in self.graph.out_edges(state.entity_id) if e.relation in allowed_set]
        else:
            req_rel: str | None = None
            if state.depth < len(self.query.relation_constraints):
                raw_rel = self.query.relation_constraints[state.depth]
                req_rel = raw_rel if raw_rel else None
            edges = self.graph.out_edges(state.entity_id, relation=req_rel)

        next_depth = state.depth + 1
        is_final_hop = next_depth == self.query.max_hops

        successors: list[tuple[Edge, SearchState]] = []
        visited = set(state.path_nodes)

        for edge in edges:
            # Hard symbolic rule 1: forbid simple cycles on the active path
            if edge.tail_id in visited:
                continue
            # Hard symbolic rule 2: enforce answer entity type on final hop
            if is_final_hop and self.query.answer_type_constraint:
                if self.graph.entity_type(edge.tail_id) != self.query.answer_type_constraint:
                    continue
            # Hard symbolic rule 3: optional 1-step lookahead dead-end check on intermediate hops
            if (
                self.query.lookahead_pruning
                and not is_final_hop
                and next_depth < len(self.query.relation_constraints)
                and self.query.relation_constraints[next_depth]
            ):
                next_req = self.query.relation_constraints[next_depth]
                if not self.graph.out_edges(edge.tail_id, relation=next_req):
                    continue

            next_state = SearchState(
                entity_id=edge.tail_id,
                depth=next_depth,
                path_nodes=state.path_nodes + (edge.tail_id,),
                path_relations=state.path_relations + (edge.relation,),
            )
            successors.append((edge, next_state))

        return successors

    def enumerate_all_answers(self, max_expansions: int = 400) -> tuple[list[str], list[list[str]], bool]:
        """Bounded BFS enumeration of reachable answers for free-form answer completeness."""
        answers: list[str] = []
        seen_ans: set[str] = set()
        evidence_paths: list[list[str]] = []
        queue: list[SearchState] = [self.initial_state()]
        expansions = 0
        truncated = False

        while queue:
            state = queue.pop(0)
            if self.is_goal(state):
                if state.entity_id not in seen_ans:
                    seen_ans.add(state.entity_id)
                    answers.append(state.entity_id)
                    evidence_paths.append(list(state.path_nodes))
                continue
            if expansions >= max_expansions:
                truncated = True
                break
            expansions += 1
            for _, nxt in self.expand(state):
                queue.append(nxt)

        return answers, evidence_paths, truncated
