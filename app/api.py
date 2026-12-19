"""HTTP 接口层：FastAPI 路由，所有业务能力通过 AppContext 注入。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .context import AppContext
from .eval.evaluator import Evaluator
from .schemas import (
    ChatRequest,
    ChatResponse,
    ComplianceCheckRequest,
    ComplianceResult,
    EvalRunRequest,
    FeedbackRequest,
    ParamResult,
    SearchRequest,
    SystemInfo,
)
from .services.rag_service import RagService

logger = logging.getLogger(__name__)


def create_app(context: AppContext | None = None) -> FastAPI:
    ctx = context or AppContext()
    service = RagService(ctx)
    evaluator = Evaluator(ctx)

    app = FastAPI(
        title="E-CommRAG · 电商企业级知识库智能问答系统",
        description="四路业务差异化 RAG：混合检索 + RRF + 精排 + 阈值拒答 + 引用溯源",
        version="1.0.0",
    )
    app.state.context = ctx

    # ---------- 系统 ----------
    @app.get("/api/system", response_model=SystemInfo)
    def system_info() -> SystemInfo:
        return service.system_info()

    @app.get("/api/system/detail")
    def system_detail() -> dict:
        ctx_now = ctx
        return {
            "system": service.system_info().model_dump(),
            "index": {
                "version": ctx_now.bundle.version,
                "docs": ctx_now.bundle.doc_count,
                "parents": len(ctx_now.bundle.parents),
                "chunks": ctx_now.bundle.chunk_count,
                "idf_terms": len(ctx_now.bundle.idf),
                "built_at": ctx_now.bundle.stats.get("built_at"),
            },
            "build_report": ctx_now.build_report.to_dict(),
            "settings": {
                "parent_size": ctx_now.settings.parent_size,
                "child_size": ctx_now.settings.child_size,
                "child_overlap": ctx_now.settings.child_overlap,
                "dense_top_k": ctx_now.settings.dense_top_k,
                "sparse_top_k": ctx_now.settings.sparse_top_k,
                "rrf_k": ctx_now.settings.rrf_k,
                "rerank_top_k": ctx_now.settings.rerank_top_k,
                "threshold": ctx_now.settings.score_threshold,
            },
            "assets": ctx_now.asset_versions,
            "trace_stats": ctx_now.traces.stats(),
        }

    # ---------- 问答与检索 ----------
    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        return service.chat(request.query, request.session_id)

    @app.post("/api/search")
    def search(request: SearchRequest) -> dict:
        return service.retrieve_debug(request.query, request.top_k)

    @app.post("/api/compliance/check", response_model=ComplianceResult)
    def compliance_check(request: ComplianceCheckRequest) -> ComplianceResult:
        return service.check_compliance(request.text)

    @app.post("/api/param/lookup", response_model=ParamResult)
    def param_lookup(request: ChatRequest) -> ParamResult:
        return service.lookup_param(request.query)

    # ---------- 知识库 ----------
    @app.get("/api/kb/docs")
    def kb_docs() -> list[dict]:
        result = []
        for doc_id, meta in sorted(ctx.bundle.docs.items()):
            chunks = [chunk for chunk in ctx.bundle.chunks.values() if chunk.doc_id == doc_id]
            result.append(
                {
                    "doc_id": doc_id,
                    "title": meta.get("title"),
                    "category": meta.get("category"),
                    "dept": meta.get("dept"),
                    "version": meta.get("version"),
                    "effective_date": meta.get("effective_date"),
                    "source": meta.get("source"),
                    "source_url": meta.get("source_url"),
                    "file_name": meta.get("file_name"),
                    "parents": meta.get("parent_count", 0),
                    "chunks": len(chunks),
                }
            )
        return result

    @app.get("/api/kb/docs/{doc_id}")
    def kb_doc_detail(doc_id: str) -> dict:
        meta = ctx.bundle.docs.get(doc_id)
        if not meta:
            raise HTTPException(status_code=404, detail="文档不存在")
        parents = [
            {"parent_id": parent.parent_id, "page": parent.page, "heading": parent.heading, "text": parent.text}
            for parent in ctx.bundle.parents.values()
            if parent.doc_id == doc_id
        ]
        chunks = [
            {"chunk_id": chunk.chunk_id, "parent_id": chunk.parent_id, "page": chunk.page, "text": chunk.text}
            for chunk in ctx.bundle.chunks.values()
            if chunk.doc_id == doc_id
        ]
        return {"meta": meta, "parents": parents, "chunks": chunks}

    # ---------- 参数库 ----------
    @app.get("/api/params")
    def params(sku_id: str | None = Query(default=None)) -> dict:
        return {
            "skus": ctx.param_repo.list_skus(),
            "rows": ctx.param_repo.list_params(sku_id),
            "backend": ctx.param_repo.name,
        }

    # ---------- 索引 ----------
    @app.post("/api/index/rebuild")
    def rebuild_index(force: bool = False) -> dict:
        report = ctx.rebuild_index(force=force)
        return {"report": report.to_dict(), "system": service.system_info().model_dump()}

    # ---------- Trace / 反馈 ----------
    @app.get("/api/traces")
    def traces(limit: int = 30, route: str = "", only_bad: bool = False) -> dict:
        return {"items": ctx.traces.list_traces(limit=limit, route=route, only_bad=only_bad), "stats": ctx.traces.stats()}

    @app.get("/api/traces/{trace_id}")
    def trace_detail(trace_id: str) -> dict:
        trace = ctx.traces.get_trace(trace_id)
        if not trace:
            raise HTTPException(status_code=404, detail="trace 不存在")
        return trace

    @app.post("/api/feedback")
    def feedback(request: FeedbackRequest) -> dict:
        result = ctx.traces.add_feedback(request.trace_id, request.value, request.comment)
        return {**result, "reason_codes": {
            "knowledge_gap": "库里没有权威知识",
            "recall_miss": "库里有但没召回",
            "generation_wrong": "召回了但答案错",
            "route_wrong": "四路分流选错",
            "slot_wrong": "参数槽位抽错",
            "compliance_misjudge": "合规判别误判",
            "citation_wrong": "答案与引用对不上",
        }}

    # ---------- 评测 ----------
    @app.post("/api/eval/run")
    def run_eval(request: EvalRunRequest) -> dict:
        report = evaluator.run(limit=request.limit, include_baseline=request.include_baseline)
        report.pop("details", None)
        return report

    @app.get("/api/eval/report")
    def eval_report() -> dict:
        path: Path = ctx.settings.eval_report_file
        if not path.exists():
            raise HTTPException(status_code=404, detail="尚未运行评测，请先调用 /api/eval/run")
        report = json.loads(path.read_text(encoding="utf-8"))
        report.pop("details", None)
        return report

    # ---------- 示例问题 ----------
    @app.get("/api/samples")
    def samples() -> dict:
        path = ctx.settings.data_dir / "samples.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    # ---------- 前端 ----------
    web_dir = ctx.settings.web_dir
    if (web_dir / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=web_dir), name="assets")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    return app
