"""API 数据契约：请求体与响应体。内部链路使用 dataclass，出口统一转成这些模型。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteType = Literal["chitchat", "param", "compliance", "doc"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="用户问题")
    session_id: str = Field(default="default", max_length=64, description="会话标识，用于多轮指代消解")


class RetrievedChunk(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    doc_name: str
    page: int
    category: str
    version: str
    effective_date: str
    source_url: str
    text: str
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    index: int
    doc_id: str
    doc_name: str
    page: int
    source_url: str
    snippet: str


class RouteDecision(BaseModel):
    route: RouteType
    resolved_query: str
    confidence: float
    reason: str
    method: str


class ComplianceResult(BaseModel):
    verdict: Literal["pass", "suspect", "violation"]
    hits: list[dict[str, str]] = Field(default_factory=list)
    reason: str = ""
    suggestion: str = ""


class ParamResult(BaseModel):
    sku_id: str | None = None
    sku_name: str | None = None
    param_name: str | None = None
    param_value: str | None = None
    unit: str | None = None
    update_time: str | None = None
    status: Literal["ok", "missing", "clarify", "error"] = "ok"
    message: str = ""
    candidates: list[str] = Field(default_factory=list)
    items: list[dict[str, str]] = Field(default_factory=list)
    sql: str = ""


class RetrievalTrace(BaseModel):
    dense: list[RetrievedChunk] = Field(default_factory=list)
    sparse: list[RetrievedChunk] = Field(default_factory=list)
    fused: list[RetrievedChunk] = Field(default_factory=list)
    reranked: list[RetrievedChunk] = Field(default_factory=list)
    top1_score: float = 0.0
    threshold: float = 0.0
    rejected: bool = False
    reject_reason: str = ""
    conflict_note: str = ""


class SystemInfo(BaseModel):
    vector_backend: str
    embedding_backend: str
    rerank_backend: str
    llm_provider: str
    llm_model: str
    db_backend: str
    index_version: str
    doc_count: int
    chunk_count: int
    threshold: float


class ChatResponse(BaseModel):
    trace_id: str
    session_id: str
    route: RouteDecision
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieval: RetrievalTrace | None = None
    compliance: ComplianceResult | None = None
    param: ParamResult | None = None
    latency_ms: int = 0
    generation_mode: str = ""
    system: SystemInfo


class FeedbackRequest(BaseModel):
    trace_id: str
    value: Literal["up", "down"]
    comment: str = ""


class TraceItem(BaseModel):
    trace_id: str
    session_id: str
    query: str
    resolved_query: str
    route: str
    answer: str
    reject_reason: str
    latency_ms: int
    top1_score: float
    chunk_ids: list[str] = Field(default_factory=list)
    citations: list[Any] = Field(default_factory=list)
    feedback: str = ""
    reason_code: str = ""
    created_at: str = ""
    index_version: str = ""


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 5


class ComplianceCheckRequest(BaseModel):
    text: str = Field(..., min_length=1)


class EvalRunRequest(BaseModel):
    limit: int = 0
    include_baseline: bool = True
