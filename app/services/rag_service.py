"""在线问答编排：路由 → 四路差异化处理 → 阈值拒答 → 引用生成 → 埋点。"""
from __future__ import annotations

import json
import logging
import time

from ..context import AppContext
from ..schemas import (
    ChatResponse,
    Citation,
    ComplianceResult,
    ParamResult,
    RetrievalTrace,
    RetrievedChunk,
    RouteDecision,
    SystemInfo,
)
from ..routing.agent import ROUTE_LABELS
from ..tracing.repository import TraceRepository

logger = logging.getLogger(__name__)

CHITCHAT_REPLY = (
    "您好，我是电商企业知识库问答助手。可以帮你做三类事情：\n"
    "① 查商品规格参数，例如“iPhone 17 的屏幕尺寸和重量是多少”；\n"
    "② 查售后与平台规则，例如“七天无理由从哪天开始算”；\n"
    "③ 判断宣传语是否违规，例如“这句话能不能用：全网最低价，包治百病”。\n"
    "请直接输入你的问题。"
)


class RagService:
    def __init__(self, context: AppContext) -> None:
        self.ctx = context

    # ---------- 系统信息 ----------
    def system_info(self) -> SystemInfo:
        ctx = self.ctx
        return SystemInfo(
            vector_backend=ctx.vector_store.name,
            embedding_backend=ctx.embedding.name,
            rerank_backend=ctx.reranker.name,
            llm_provider=(ctx.llm.name if ctx.llm else "extractive"),
            llm_model=(ctx.llm.model if ctx.llm else "抽取式生成器（未配置 API Key）"),
            db_backend=ctx.param_repo.name,
            index_version=ctx.bundle.version,
            doc_count=ctx.bundle.doc_count,
            chunk_count=ctx.bundle.chunk_count,
            threshold=ctx.settings.score_threshold,
        )

    # ---------- 检索调试 ----------
    def retrieve_debug(self, query: str, top_k: int = 5) -> dict:
        started = time.perf_counter()
        routed = self.ctx.router.route(query, session_id="__debug__")
        result = self.ctx.retriever.retrieve(routed["resolved_query"], top_k=top_k)
        return {
            "route": routed,
            "retrieval": result.to_trace(),
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "threshold": self.ctx.settings.score_threshold,
        }

    def check_compliance(self, text: str) -> ComplianceResult:
        return self.ctx.compliance.check(text)

    def lookup_param(self, query: str) -> ParamResult:
        return self.ctx.param_service.lookup(query)

    # ---------- 主链路 ----------
    def chat(self, query: str, session_id: str = "default") -> ChatResponse:
        ctx = self.ctx
        started = time.perf_counter()
        trace_id = ctx.traces.new_trace_id()
        routed = ctx.router.route(query, session_id)
        resolved = routed["resolved_query"]
        route = routed["route"]

        answer = ""
        citations: list[Citation] = []
        retrieval: RetrievalTrace | None = None
        compliance_result: ComplianceResult | None = None
        param_result: ParamResult | None = None
        reject_reason = ""
        generation_mode = "rule"

        if route == "chitchat":
            answer = self._chitchat_answer(resolved)
            generation_mode = "llm:chat" if ctx.llm else "template"
        elif route == "param":
            param_result = ctx.param_service.lookup(resolved)
            answer = ctx.param_service.render_answer(param_result)
            generation_mode = "sql-template"
            if param_result.status != "ok":
                reject_reason = f"参数链路未命中（{param_result.status}）"
        elif route == "compliance":
            compliance_result = ctx.compliance.check(resolved)
            if compliance_result.verdict != "pass":
                answer = ctx.compliance.render_answer(compliance_result)
                reject_reason = f"合规判别：{compliance_result.verdict}"
                generation_mode = "compliance-rule"
            else:
                retrieval_query = f"广告宣传合规 极限词 违规判定 平台规则 {resolved}"
                result = ctx.retriever.retrieve(retrieval_query)
                retrieval = self._build_trace(result, ctx.settings.score_threshold)
                if result.top1_score < ctx.settings.score_threshold:
                    answer = (
                        "**判定：未发现违规表述**\n\n"
                        "关键词黑名单与语义规则均未命中，可以按当前文案发布。\n\n"
                        f"提示：本次未检索到足够相关的规则条文（Top-1 相关分 {result.top1_score:.2f}），"
                        "如需引用具体条款，请查阅《广告法》第九条或转人工复核。"
                    )
                    generation_mode = "compliance-rule"
                else:
                    generated = ctx.generator.generate(resolved, result.reranked)
                    if "无法回答" in generated.answer:
                        answer = "**判定：未发现违规表述**\n\n关键词黑名单与语义规则均未命中，可按当前文案发布。"
                        generation_mode = "compliance-rule"
                    else:
                        answer = "未命中关键词黑名单，语义判别通过。\n\n" + generated.answer
                        citations = generated.citations
                        generation_mode = generated.mode
        else:
            result = ctx.retriever.retrieve(resolved)
            retrieval = self._build_trace(result, ctx.settings.score_threshold)
            if result.top1_score < ctx.settings.score_threshold:
                answer = (
                    f"知识库中没有检索到可靠依据（Top-1 相关分 {result.top1_score:.2f}，"
                    f"低于阈值 {ctx.settings.score_threshold:.2f}），为避免编造，本次不生成答案。\n"
                    "建议：换一种问法，或补充商品/订单/规则名称，也可以转人工客服。"
                )
                reject_reason = f"相关分 {result.top1_score:.2f} < 阈值 {ctx.settings.score_threshold}"
                retrieval.rejected = True
                retrieval.reject_reason = reject_reason
                generation_mode = "gate-reject"
            else:
                generated = ctx.generator.generate(resolved, result.reranked)
                answer = generated.answer
                citations = generated.citations
                generation_mode = generated.mode
                retrieval.conflict_note = generated.conflict_note
                if "无法回答" in answer:
                    reject_reason = "生成判定资料不足"

        trace_id = self._persist_trace(
            trace_id, session_id, query, routed, answer, citations,
            reject_reason, started, retrieval, generation_mode,
        )
        return self._response(
            trace_id, session_id, routed, answer, citations, retrieval,
            compliance_result, param_result, started, generation_mode,
        )

    # ---------- 内部工具 ----------
    def _chitchat_answer(self, query: str) -> str:
        ctx = self.ctx
        if ctx.llm is not None and ctx.llm.available:
            try:
                result = ctx.llm.chat(
                    [
                        {"role": "system", "content": "你是电商企业知识库助手，简短礼貌地回答寒暄，并引导用户提出商品参数、售后政策或合规判断类问题。"},
                        {"role": "user", "content": query},
                    ],
                    max_tokens=200,
                )
                if result.text:
                    return result.text
            except Exception as exc:  # noqa: BLE001
                logger.warning("闲聊生成失败：%s", exc)
        return CHITCHAT_REPLY

    def _build_trace(self, result, threshold: float) -> RetrievalTrace:
        def convert(hits) -> list[RetrievedChunk]:
            return [RetrievedChunk(**hit.to_payload()) for hit in hits]

        return RetrievalTrace(
            dense=convert(result.dense[:10]),
            sparse=convert(result.sparse[:10]),
            fused=convert(result.fused[:10]),
            reranked=convert(result.reranked),
            top1_score=round(result.top1_score, 4),
            threshold=threshold,
        )

    def _persist_trace(
        self,
        trace_id: str,
        session_id: str,
        query: str,
        routed: dict,
        answer: str,
        citations: list[Citation],
        reject_reason: str,
        started: float,
        retrieval: RetrievalTrace | None,
        generation_mode: str,
    ) -> str:
        ctx = self.ctx
        latency_ms = int((time.perf_counter() - started) * 1000)
        payload = {
            "trace_id": trace_id,
            "session_id": session_id,
            "query": query,
            "resolved_query": routed["resolved_query"],
            "route": routed["route"],
            "route_confidence": routed["confidence"],
            "route_method": routed["method"],
            "chunk_ids": json.dumps([hit.chunk_id for hit in (retrieval.reranked if retrieval else [])], ensure_ascii=False),
            "scores": json.dumps(
                [hit.rerank_score for hit in (retrieval.reranked if retrieval else [])], ensure_ascii=False
            ),
            "answer": answer,
            "citations": json.dumps([citation.model_dump() for citation in citations], ensure_ascii=False),
            "reject_reason": reject_reason,
            "latency_ms": latency_ms,
            "top1_score": retrieval.top1_score if retrieval else 0.0,
            "generation_mode": generation_mode,
            "index_version": ctx.bundle.version,
            "asset_versions": json.dumps(ctx.asset_versions, ensure_ascii=False),
        }
        ctx.traces.save_trace(payload)
        if reject_reason:
            trace = ctx.traces.get_trace(trace_id) or {}
            reason_code = TraceRepository.attribute(trace)
            ctx.traces.add_badcase(trace_id, reason_code, detail=f"自动入台账：{reject_reason}")
        return trace_id

    def _response(
        self,
        trace_id: str,
        session_id: str,
        routed: dict,
        answer: str,
        citations: list[Citation],
        retrieval: RetrievalTrace | None,
        compliance_result: ComplianceResult | None,
        param_result: ParamResult | None,
        started: float,
        generation_mode: str,
    ) -> ChatResponse:
        ctx = self.ctx
        return ChatResponse(
            trace_id=trace_id,
            session_id=session_id,
            route=RouteDecision(
                route=routed["route"],
                resolved_query=routed["resolved_query"],
                confidence=routed["confidence"],
                reason=f"{ROUTE_LABELS.get(routed['route'], routed['route'])}｜{routed['reason']}（{routed['method']}）",
                method=routed["method"],
            ),
            answer=answer,
            citations=citations,
            retrieval=retrieval,
            compliance=compliance_result,
            param=param_result,
            latency_ms=int((time.perf_counter() - started) * 1000),
            generation_mode=generation_mode,
            system=self.system_info(),
        )
