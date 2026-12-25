"""Module 1: Dual-channel entity linker (lexical + calibrated dense semantic matching) and LLM query planner."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kgqa_hybrid.graph.repository import GraphRepository, normalize_text
from kgqa_hybrid.llm.client import CachedLLMClient


@dataclass
class LinkCandidate:
    entity_id: str
    name: str
    entity_type: str
    score: float
    channel: str
    raw_semantic_score: float | None = None
    calibrated_semantic_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "entity_type": self.entity_type,
            "score": round(float(self.score), 4),
            "channel": self.channel,
            "raw_semantic_score": None if self.raw_semantic_score is None else round(float(self.raw_semantic_score), 4),
            "calibrated_semantic_score": None
            if self.calibrated_semantic_score is None
            else round(float(self.calibrated_semantic_score), 4),
        }


@dataclass
class QueryPlan:
    question: str
    start_entity_text: str
    relation_constraints: list[str]
    answer_type: str | None
    task_mode: str  # "set" | "hybrid_text"
    confidence: float
    source: str  # "llm" | "rule_fallback"
    raw_output: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "start_entity_text": self.start_entity_text,
            "relation_constraints": self.relation_constraints,
            "answer_type": self.answer_type,
            "task_mode": self.task_mode,
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
        }


class DualChannelEntityLinker:
    """Combines lexical inverted lookup with optional calibrated BGE semantic retrieval."""

    def __init__(
        self,
        graph: GraphRepository,
        entity_ids: list[str] | None = None,
        raw_embeddings: np.ndarray | None = None,
        cal_embeddings: np.ndarray | None = None,
        encode_fn=None,
        calibrate_query_fn=None,
    ) -> None:
        self.graph = graph
        self._all_names: list[tuple[str, str, str]] = [
            (e.entity_id, e.name, normalize_text(e.name)) for e in graph.entities.values()
        ]
        self.entity_ids = entity_ids or []
        self.raw_embeddings = raw_embeddings
        self.cal_embeddings = cal_embeddings
        self.encode_fn = encode_fn
        self.calibrate_query_fn = calibrate_query_fn

    def link(
        self,
        mention: str,
        top_k: int = 5,
        use_calibration: bool = True,
        preferred_type: str | None = None,
    ) -> list[LinkCandidate]:
        query_norm = normalize_text(mention)
        if not query_norm:
            return []

        candidates: dict[str, LinkCandidate] = {}

        # Channel A1: exact normalized match
        exact_ids = self.graph.exact_lookup(mention)
        for eid in exact_ids:
            ent = self.graph.get_entity(eid)
            if ent is None:
                continue
            boost = 0.02 if preferred_type and ent.entity_type == preferred_type else 0.0
            candidates[eid] = LinkCandidate(
                entity_id=eid,
                name=ent.name,
                entity_type=ent.entity_type,
                score=min(1.0, 0.98 + boost),
                channel="exact",
            )

        # Channel A2: substring & fuzzy lexical fallback if no exact hit
        if not candidates:
            scored_lex: list[tuple[float, str, str]] = []
            for eid, name, norm in self._all_names:
                if not norm:
                    continue
                if query_norm in norm or norm in query_norm:
                    ratio = min(len(query_norm), len(norm)) / max(len(query_norm), len(norm))
                    if ratio >= 0.45:
                        scored_lex.append((0.75 + 0.2 * ratio, eid, "substring"))
                        continue
                # Quick length filter before difflib
                if abs(len(norm) - len(query_norm)) <= max(8, len(query_norm) // 2):
                    sim = difflib.SequenceMatcher(None, query_norm, norm).ratio()
                    if sim >= 0.68:
                        scored_lex.append((0.88 * sim, eid, "fuzzy"))
            scored_lex.sort(key=lambda x: x[0], reverse=True)
            for sc, eid, ch in scored_lex[:top_k]:
                ent = self.graph.get_entity(eid)
                if ent is not None:
                    candidates[eid] = LinkCandidate(
                        entity_id=eid,
                        name=ent.name,
                        entity_type=ent.entity_type,
                        score=sc,
                        channel=ch,
                    )

        # Channel B: Dense semantic matching (raw vs calibrated embeddings)
        if self.encode_fn is not None and self.raw_embeddings is not None and len(self.entity_ids) > 0:
            q_raw = self.encode_fn([mention])[0]
            q_raw_norm = q_raw / max(float(np.linalg.norm(q_raw)), 1e-8)
            raw_sims = self.raw_embeddings @ q_raw_norm

            if use_calibration and self.cal_embeddings is not None and self.calibrate_query_fn is not None:
                q_cal = self.calibrate_query_fn(q_raw)
                cal_sims = self.cal_embeddings @ q_cal
                primary_sims = cal_sims
                ch_label = "semantic_calibrated"
            else:
                cal_sims = None
                primary_sims = raw_sims
                ch_label = "semantic_raw"

            top_idx = np.argsort(-primary_sims)[: top_k * 2]
            for idx in top_idx:
                eid = self.entity_ids[int(idx)]
                ent = self.graph.get_entity(eid)
                if ent is None:
                    continue
                p_sim = float(primary_sims[int(idx)])
                r_sim = float(raw_sims[int(idx)])
                c_sim = float(cal_sims[int(idx)]) if cal_sims is not None else None
                if p_sim < 0.42:
                    continue
                if eid in candidates:
                    candidates[eid].raw_semantic_score = r_sim
                    candidates[eid].calibrated_semantic_score = c_sim
                    candidates[eid].score = max(candidates[eid].score, p_sim)
                else:
                    candidates[eid] = LinkCandidate(
                        entity_id=eid,
                        name=ent.name,
                        entity_type=ent.entity_type,
                        score=p_sim,
                        channel=ch_label,
                        raw_semantic_score=r_sim,
                        calibrated_semantic_score=c_sim,
                    )

        ordered = sorted(candidates.values(), key=lambda c: c.score, reverse=True)
        return ordered[:top_k]


class QueryPlanner:
    """Translates natural language questions into validated KG multi-hop plans."""

    def __init__(self, graph: GraphRepository, llm: CachedLLMClient | None = None) -> None:
        self.graph = graph
        self.llm = llm
        self.valid_relations = set(graph.relation_names)
        self.valid_types = set(graph.entity_types)

    def plan(self, question: str, use_llm: bool = True) -> QueryPlan:
        if use_llm and self.llm is not None and self.llm.is_available:
            try:
                return self._plan_with_llm(question)
            except Exception:
                pass
        return self._plan_rule_fallback(question)

    def _plan_with_llm(self, question: str) -> QueryPlan:
        sys_prompt = (
            "你是学术知识图谱多跳查询规划器。只能将用户问题解析为结构化 JSON 计划，严禁直接编造或输出最终答案。\n"
            f"合法关系白名单：{list(self.graph.relation_names)}\n"
            f"合法答案类型白名单：{list(self.graph.entity_types)}\n"
            "输出严格 JSON，包含字段：\n"
            '- "start_entity": 起点实体名称（论文题名不带书名号，人名/机构名保留原名）\n'
            '- "relation_constraints": 1~4 跳关系列表（仅当纯论文内容问答时可为空数组 []）\n'
            '- "answer_type": 合法答案类型之一，或 null\n'
            '- "task_mode": 若询问论文方法/贡献/数据集/指标/结论/局限或需要文本证据综合则为 "hybrid_text"，纯图谱实体枚举则为 "set"\n'
            '- "confidence": 0~1 浮点数'
        )
        assert self.llm is not None
        raw_text, _ = self.llm.complete(sys_prompt, f"用户问题：{question}", json_mode=True, tag="query_plan")
        data = json.loads(raw_text)
        rels = [r for r in data.get("relation_constraints", []) if r in self.valid_relations][:4]
        atype = data.get("answer_type")
        if atype not in self.valid_types:
            atype = None
        mode = data.get("task_mode", "hybrid_text")
        if mode not in ("set", "hybrid_text"):
            mode = "hybrid_text"
        return QueryPlan(
            question=question,
            start_entity_text=str(data.get("start_entity", "")).strip(),
            relation_constraints=rels,
            answer_type=atype,
            task_mode=mode,
            confidence=float(data.get("confidence", 0.8)),
            source="llm",
            raw_output=data,
        )

    def _plan_rule_fallback(self, question: str) -> QueryPlan:
        """Deterministic rule parser for offline smoke tests or paper-title queries."""
        q = question.strip()
        # Extract title inside 《...》 if present
        m_title = re.search(r"《([^》]+)》", q)
        if m_title:
            title = m_title.group(1).strip()
            if any(k in q for k in ("作者", "谁写")):
                return QueryPlan(q, title, ["作者"], "研究者", "set", 0.85, "rule_fallback")
            if any(k in q for k in ("引用", "参考")):
                rels = ["引用", "作者"] if "作者" in q else ["引用"]
                atype = "研究者" if "作者" in q else "论文"
                return QueryPlan(q, title, rels, atype, "set", 0.82, "rule_fallback")
            if any(k in q for k in ("发表", "期刊", "会议", "出版")):
                return QueryPlan(q, title, ["发表于"], "出版源", "set", 0.85, "rule_fallback")
            return QueryPlan(q, title, [], None, "hybrid_text", 0.88, "rule_fallback")

        # Heuristic relation extraction for Chinese multi-hop queries
        rels: list[str] = []
        if "合作" in q or "合著" in q or "一起写" in q:
            count_coop = 2 if ("合作者的合作" in q or q.count("合作") >= 2) else 1
            rels.extend(["合作"] * count_coop)
        if any(k in q for k in ("任职", "机构", "单位", "工作")):
            rels.append("任职于")
        if "上级" in q:
            rels.append("上级机构")
        if "国家" in q or "位于" in q:
            rels.append("位于")

        atype: str | None = None
        if rels:
            last = rels[-1]
            type_map = {"合作": "研究者", "任职于": "机构", "上级机构": "机构", "位于": "国家", "发表于": "出版源"}
            atype = type_map.get(last)

        # Extract leading English/Chinese entity name before first Chinese verb/particle
        m_ent = re.match(r"([A-Za-z0-9\-\.\s'\u00C0-\u024F]{3,60})", q)
        start = m_ent.group(1).strip() if m_ent else q[:24]
        mode = "set" if rels else "hybrid_text"
        return QueryPlan(q, start, rels[:4], atype, mode, 0.72 if rels else 0.55, "rule_fallback")
