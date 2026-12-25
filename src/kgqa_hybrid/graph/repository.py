"""Unified Academic Knowledge Graph & Paper Evidence Repository."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


def normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for robust matching."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass(frozen=True, slots=True)
class Entity:
    entity_id: str
    name: str
    entity_type: str


@dataclass(frozen=True, slots=True)
class Edge:
    head_id: str
    relation: str
    tail_id: str


@dataclass(frozen=True, slots=True)
class EvidenceDoc:
    doc_id: str
    paper_id: str
    paper_title: str
    text: str
    key_entities: tuple[str, ...] = ()
    question_type: str = ""
    is_noise: bool = False


class GraphRepository:
    """In-memory indexed academic knowledge graph + linked paper evidence store."""

    def __init__(
        self,
        entities: dict[str, Entity],
        triples: list[Edge],
        relations: list[dict],
        evidence_docs: dict[str, EvidenceDoc] | None = None,
    ) -> None:
        self.entities = entities
        self.triples = triples
        self.relations_meta = relations
        self.evidence_docs = evidence_docs or {}

        self._out_edges: dict[str, list[Edge]] = defaultdict(list)
        self._out_by_rel: dict[tuple[str, str], list[Edge]] = defaultdict(list)
        self._in_degree: dict[str, int] = defaultdict(int)
        self._out_degree: dict[str, int] = defaultdict(int)
        self._entities_by_type: dict[str, list[Entity]] = defaultdict(list)
        self._name_to_ids: dict[str, list[str]] = defaultdict(list)
        self._paper_to_docs: dict[str, list[EvidenceDoc]] = defaultdict(list)

        for ent in entities.values():
            self._entities_by_type[ent.entity_type].append(ent)
            norm = normalize_text(ent.name)
            if norm:
                self._name_to_ids[norm].append(ent.entity_id)

        for edge in triples:
            self._out_edges[edge.head_id].append(edge)
            self._out_by_rel[(edge.head_id, edge.relation)].append(edge)
            self._out_degree[edge.head_id] += 1
            self._in_degree[edge.tail_id] += 1

        for doc in self.evidence_docs.values():
            self._paper_to_docs[doc.paper_id].append(doc)

        self.relation_names: tuple[str, ...] = tuple(r["name"] for r in relations)
        self.entity_types: tuple[str, ...] = tuple(sorted(self._entities_by_type.keys()))
        self.max_out_degree: int = max(self._out_degree.values(), default=1)
        self.max_in_degree: int = max(self._in_degree.values(), default=1)

    @classmethod
    def from_dir(cls, data_dir: str | Path) -> "GraphRepository":
        base = Path(data_dir)
        graph_dir = base / "graph"
        evidence_dir = base / "evidence"

        entities: dict[str, Entity] = {}
        with (graph_dir / "entities.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ent = Entity(
                    entity_id=row["entity_id"],
                    name=row["name"],
                    entity_type=row["entity_type"],
                )
                entities[ent.entity_id] = ent

        triples: list[Edge] = []
        with (graph_dir / "triples.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                triples.append(
                    Edge(
                        head_id=row["head_id"],
                        relation=row["relation"],
                        tail_id=row["tail_id"],
                    )
                )

        with (graph_dir / "relations.json").open("r", encoding="utf-8") as f:
            relations = json.load(f)

        evidence_docs: dict[str, EvidenceDoc] = {}
        ev_file = evidence_dir / "evidence_corpus.jsonl"
        if ev_file.exists():
            with ev_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    doc = EvidenceDoc(
                        doc_id=row["doc_id"],
                        paper_id=row["paper_id"],
                        paper_title=row["paper_title"],
                        text=row["text"],
                        key_entities=tuple(row.get("key_entities", [])),
                        question_type=row.get("question_type", ""),
                        is_noise=bool(row.get("is_noise", False)),
                    )
                    evidence_docs[doc.doc_id] = doc

        return cls(entities, triples, relations, evidence_docs)

    def get_entity(self, entity_id: str) -> Entity | None:
        return self.entities.get(entity_id)

    def entity_name(self, entity_id: str) -> str:
        ent = self.entities.get(entity_id)
        return ent.name if ent else entity_id

    def entity_type(self, entity_id: str) -> str:
        ent = self.entities.get(entity_id)
        return ent.entity_type if ent else "未知"

    def out_edges(self, entity_id: str, relation: str | None = None) -> list[Edge]:
        if relation is None:
            return self._out_edges.get(entity_id, [])
        return self._out_by_rel.get((entity_id, relation), [])

    def out_degree(self, entity_id: str) -> int:
        return self._out_degree.get(entity_id, 0)

    def in_degree(self, entity_id: str) -> int:
        return self._in_degree.get(entity_id, 0)

    def type_count(self, entity_type: str) -> int:
        return len(self._entities_by_type.get(entity_type, []))

    def entities_of_type(self, entity_type: str) -> list[Entity]:
        return self._entities_by_type.get(entity_type, [])

    def exact_lookup(self, name: str) -> list[str]:
        return self._name_to_ids.get(normalize_text(name), [])

    def docs_for_paper(self, paper_id: str) -> list[EvidenceDoc]:
        return self._paper_to_docs.get(paper_id, [])

    def all_evidence_docs(self) -> list[EvidenceDoc]:
        return list(self.evidence_docs.values())

    def format_path_as_evidence(self, path_nodes: Iterable[str], relations: Iterable[str]) -> str:
        nodes = list(path_nodes)
        rels = list(relations)
        segments: list[str] = []
        for idx, rel in enumerate(rels):
            if idx + 1 < len(nodes):
                h_name = self.entity_name(nodes[idx])
                t_name = self.entity_name(nodes[idx + 1])
                segments.append(f"({h_name}) -[{rel}]-> ({t_name})")
        return " ; ".join(segments)

    def summary(self) -> dict[str, object]:
        return {
            "num_entities": len(self.entities),
            "num_triples": len(self.triples),
            "num_relations": len(self.relation_names),
            "num_entity_types": len(self.entity_types),
            "num_evidence_docs": len(self.evidence_docs),
            "entity_type_counts": {k: len(v) for k, v in sorted(self._entities_by_type.items())},
        }
