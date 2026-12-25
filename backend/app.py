"""FastAPI backend for KGQA-Hybrid: Multi-Hop Reasoning, Feature Calibration & Hallucination Suppression."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from backend.schemas import AskRequest, CompareRequest  # noqa: E402
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.pipeline import HybridReasoningPipeline, PipelineOptions  # noqa: E402

_pipeline: HybridReasoningPipeline | None = None


def get_pipeline() -> HybridReasoningPipeline:
    global _pipeline
    if _pipeline is None:
        load_neural = os.environ.get("KGQA_LOAD_NEURAL", "1") != "0"
        _pipeline = HybridReasoningPipeline(
            cfg=load_config(),
            load_neural=load_neural,
            include_demo_corpus=True,
        )
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="KGQA-Hybrid 知识图谱多跳推理与幻觉抑制系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

FIGURES_DIR = resolve_path("outputs/figures")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Frontend not built yet. Visit /docs for FastAPI Swagger UI."}
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict[str, Any]:
    pipe = get_pipeline()
    graph_summary = pipe.graph.summary()
    graph_summary["demo_evidence_docs"] = pipe._demo_doc_count
    return {
        "status": "ok",
        "graph": graph_summary,
        "modules": {
            "llm_configured": pipe.llm.is_available,
            "encoder_loaded": pipe.encoder is not None,
            "calibrator_loaded": pipe.calibrator is not None,
            "reranker_loaded": pipe.reranker is not None,
            "verifier_loaded": pipe.verifier is not None,
            "classifier_loaded": pipe.classifier is not None,
        },
    }


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    """Curated demo questions covering all 4 showcase scenarios + sample multi-hop compare tasks."""
    return {
        "qa_presets": [
            {
                "id": "demo_multihop",
                "tag": "多跳路径搜索",
                "question": "Federico Lebrón 的合作者在哪个机构工作？",
                "noise_ratio": 0.0,
                "desc": "2 跳学术图谱状态空间搜索（合作 → 任职于），直观展示 Hybrid-A* 剪枝与搜索树。",
            },
            {
                "id": "demo_evidence_noise",
                "tag": "对比重排 + NLI 核验",
                "question": "论文《ReasoNet》提出了什么方法或模型？其核心贡献是什么？",
                "noise_ratio": 0.3,
                "desc": "注入 30% 噪声干扰论文，展示 BGE 对比重排滤噪 + Erlangshen-NLI 逐句事实一致性校验。",
            },
            {
                "id": "demo_longtail",
                "tag": "长尾特征校准",
                "question": "论文《A hidden Markov model based keyword recognition system》研究的是什么任务或问题？",
                "noise_ratio": 0.3,
                "desc": "展示 LFCU + Signed-Tukey + Top-K 统计矩校准对长尾论文/实体语义对齐的提升。",
            },
            {
                "id": "demo_abstain",
                "tag": "不可答保守拒答",
                "question": "论文《Quantum Banana Folding for Mars Tourism 2099》提出了什么架构？",
                "noise_ratio": 0.3,
                "desc": "图外虚构实体陷阱题，展示双阶段拒答门控主动触发 ABSTAIN，防止大模型幻觉编造。",
            },
            {
                "id": "demo_classic_ai",
                "tag": "经典AI原理问答",
                "question": "Transformer 的核心架构是什么？",
                "noise_ratio": 0.3,
                "desc": "基于在线演示层严格隔离的 28 篇经典 AI 基础论文证据包，展示高噪下的对比重排与 NLI 逐句核验。",
            },
        ],
        "compare_presets": [
            {
                "label": "4 跳跨国学术合作网络（A5092005408：合作→合作→任职于→位于）",
                "start_entity_id": "A5092005408",
                "relations": ["合作", "合作", "任职于", "位于"],
                "answer_type": "国家",
            },
            {
                "label": "3 跳研究者合作机构（A5070872826：合作→合作→任职于）",
                "start_entity_id": "A5070872826",
                "relations": ["合作", "合作", "任职于"],
                "answer_type": "机构",
            },
            {
                "label": "2 跳机构国家定位（A5007635991：任职于→位于）",
                "start_entity_id": "A5007635991",
                "relations": ["任职于", "位于"],
                "answer_type": "国家",
            },
        ],
    }


@app.post("/api/qa/ask")
def ask_question(req: AskRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    opts = PipelineOptions(
        engine_name=req.engine_name,
        budget=req.budget,
        use_llm=req.use_llm,
        use_calibration=req.use_calibration,
        use_reranker=req.use_reranker,
        use_verifier=req.use_verifier,
        noise_ratio=req.noise_ratio,
        rerank_threshold=req.rerank_threshold,
        reject_threshold=req.reject_threshold,
        verify_threshold=req.verify_threshold,
    )
    return pipe.answer(req.question, opts=opts)


@app.post("/api/search/compare")
def compare_search(req: CompareRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    if pipe.graph.get_entity(req.start_entity_id) is None:
        raise HTTPException(status_code=404, detail=f"Entity not found: {req.start_entity_id}")
    return pipe.compare_engines(
        start_entity_id=req.start_entity_id,
        relations=req.relations,
        answer_type=req.answer_type,
        budget=req.budget,
    )


def _read_json_if_exists(rel: str) -> dict[str, Any] | None:
    p = resolve_path(rel)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/calibration/diagnose")
def calibration_diagnose() -> dict[str, Any]:
    data = _read_json_if_exists("outputs/exp2_calibration.json")
    if data is None:
        return {"ready": False, "message": "Experiment 2 results not generated yet."}
    return {"ready": True, "data": data}


@app.get("/api/experiments/summary")
def experiments_summary() -> dict[str, Any]:
    return {
        "exp1_search_ga": _read_json_if_exists("outputs/exp1_search_ga.json"),
        "exp2_calibration": _read_json_if_exists("outputs/exp2_calibration.json"),
        "exp3_4_hallucination": _read_json_if_exists("outputs/exp3_4_hallucination.json"),
        "exp5_freeform": _read_json_if_exists("outputs/exp5_freeform.json"),
        "exp5_cross_judge": _read_json_if_exists("outputs/exp5_cross_judge.json"),
        "exp6_composite": _read_json_if_exists("outputs/exp6_composite.json"),
        "training_logs": _read_json_if_exists("outputs/train_reranker_verifier.json"),
    }
