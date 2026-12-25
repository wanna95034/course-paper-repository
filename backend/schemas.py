"""Pydantic request/response schemas for FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=400)
    engine_name: str = Field(default="Hybrid-A*")
    budget: int = Field(default=100, ge=5, le=500)
    use_llm: bool = Field(default=True)
    use_calibration: bool = Field(default=True)
    use_reranker: bool = Field(default=True)
    use_verifier: bool = Field(default=True)
    noise_ratio: float = Field(default=0.0, ge=0.0, le=0.6)
    rerank_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    reject_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    verify_threshold: float = Field(default=0.50, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    start_entity_id: str
    relations: list[str] = Field(..., min_length=1, max_length=4)
    answer_type: str | None = None
    budget: int = Field(default=100, ge=10, le=300)
