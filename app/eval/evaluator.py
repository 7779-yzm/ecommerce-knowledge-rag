"""效果评估：120 条分类型测试集 → Recall@5 / 答案准确率 / 忠实度（幻觉率）/ 引用率 / P95。

指标口径与方案一致：
- Recall@5：标准答案所在文档是否进入检索 Top-5（文档级）；
- 准确率：答案是否覆盖标准答案的关键词（可配置：“A|B”表示二选一）；
- 幻觉率：1 - 句子级支撑率，句子内容 token 有 70% 以上能在检索上下文中找到即视为有据；
- 引用率：答案是否带 [n] 引用；
- 延迟：端到端耗时的 P95。
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from ..context import AppContext
from ..text import normalize_for_match, split_sentences, tokenize
from ..tracing.repository import TraceRepository

logger = logging.getLogger(__name__)

SKIP_PREFIXES = ("根据知识库相关规定", "依据：", "版本提示", "建议", "如需", "若您")


class Evaluator:
    def __init__(self, context: AppContext) -> None:
        self.ctx = context
        self.testset_path = context.settings.data_dir / "testset.jsonl"

    def load_testset(self) -> list[dict]:
        if not self.testset_path.exists():
            return []
        items: list[dict] = []
        for line in self.testset_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                items.append(json.loads(line))
        return items

    # ---------- 单项评测 ----------
    def _keyword_hit(self, answer: str, keywords: list[str]) -> bool:
        if not keywords:
            return bool(answer)
        text = normalize_for_match(answer).replace(" ", "")
        for keyword in keywords:
            alternatives = [normalize_for_match(item).replace(" ", "") for item in keyword.split("|") if item]
            if not any(alt in text for alt in alternatives):
                return False
        return True

    def _faithfulness(self, answer: str, context_text: str) -> float:
        context_tokens = set(tokenize(context_text, self.ctx.lexicon))
        sentences = [
            sentence for sentence in split_sentences(answer)
            if len(sentence) >= 12 and not sentence.startswith(SKIP_PREFIXES)
        ]
        if not sentences:
            return 1.0
        supported = 0
        for sentence in sentences:
            tokens = set(tokenize(re.sub(r"\[\d+\]", "", sentence), self.ctx.lexicon))
            if not tokens:
                supported += 1
                continue
            coverage = len(tokens & context_tokens) / len(tokens)
            if coverage >= 0.7:
                supported += 1
        return supported / len(sentences)

    def _run_doc_item(self, item: dict) -> dict:
        started = time.perf_counter()
        query = item["question"]
        result = self.ctx.retriever.retrieve(query)
        latency = int((time.perf_counter() - started) * 1000)
        top_docs = [hit.chunk.doc_id for hit in result.reranked]
        gold_docs = item.get("gold_doc_ids", [])
        recall = all(doc_id in top_docs for doc_id in gold_docs) if gold_docs else False
        gold_rank = next((index + 1 for index, doc_id in enumerate(top_docs) if doc_id in gold_docs), 0)
        top1_hit = bool(top_docs) and top_docs[0] in gold_docs

        if item.get("subtype") == "no_answer":
            rejected = result.top1_score < self.ctx.settings.score_threshold
            return {
                "id": item["id"],
                "type": "doc",
                "subtype": "no_answer",
                "question": query,
                "recall": None,
                "correct": rejected,
                "rejected": rejected,
                "top1": result.top1_score,
                "latency_ms": latency,
                "answer": "",
                "detail": "无答案类：期望拒答" if rejected else "未拒答，存在编造风险",
            }

        generated = self.ctx.generator.generate(query, result.reranked)
        contexts = "\n".join(hit.parent.text for hit in result.reranked)
        faith = self._faithfulness(generated.answer, contexts)
        correct = self._keyword_hit(generated.answer, item.get("gold_keywords", []))
        return {
            "id": item["id"],
            "type": "doc",
            "subtype": item.get("subtype", "single"),
            "question": query,
            "recall": recall,
            "gold_rank": gold_rank,
            "top1_hit": top1_hit,
            "correct": correct,
            "rejected": False,
            "top1": result.top1_score,
            "latency_ms": latency,
            "answer": generated.answer,
            "faithfulness": round(faith, 4),
            "has_citation": bool(re.search(r"\[\d+\]", generated.answer)),
            "detail": "" if correct else f"缺少关键词：{item.get('gold_keywords')}",
        }

    def _run_param_item(self, item: dict) -> dict:
        started = time.perf_counter()
        result = self.ctx.param_service.lookup(item["question"])
        answer = self.ctx.param_service.render_answer(result)
        latency = int((time.perf_counter() - started) * 1000)
        expected = str(item.get("gold_value", ""))
        correct = result.status == "ok" and normalize_for_match(expected) in normalize_for_match(answer)
        return {
            "id": item["id"],
            "type": "param",
            "subtype": "param",
            "question": item["question"],
            "recall": None,
            "correct": correct,
            "rejected": result.status != "ok",
            "top1": 1.0 if result.status == "ok" else 0.0,
            "latency_ms": latency,
            "answer": answer,
            "detail": "" if correct else f"期望 {expected}，实际状态 {result.status}",
        }

    def _run_compliance_item(self, item: dict) -> dict:
        started = time.perf_counter()
        result = self.ctx.compliance.check(item["question"])
        latency = int((time.perf_counter() - started) * 1000)
        expected = item.get("expect", "pass")
        correct = result.verdict == expected or (expected == "violation" and result.verdict == "suspect")
        return {
            "id": item["id"],
            "type": "compliance",
            "subtype": "compliance",
            "question": item["question"],
            "recall": None,
            "correct": correct,
            "rejected": result.verdict != "pass",
            "top1": 1.0 if result.verdict != "pass" else 0.0,
            "latency_ms": latency,
            "answer": result.verdict,
            "detail": "" if correct else f"期望 {expected}，实际 {result.verdict}",
        }

    # ---------- 全量评测 ----------
    def run(self, limit: int = 0, include_baseline: bool = True) -> dict:
        items = self.load_testset()
        if limit:
            items = items[:limit]
        results: list[dict] = []
        for item in items:
            try:
                if item["type"] == "doc":
                    results.append(self._run_doc_item(item))
                elif item["type"] == "param":
                    results.append(self._run_param_item(item))
                else:
                    results.append(self._run_compliance_item(item))
            except Exception as exc:  # noqa: BLE001 - 单条失败不终断
                logger.exception("评测用例失败 %s", item.get("id"))
                results.append(
                    {"id": item.get("id"), "type": item.get("type"), "correct": False, "detail": f"异常：{exc}",
                     "recall": None, "latency_ms": 0, "top1": 0.0, "answer": "", "question": item.get("question", "")}
                )

        doc_items = [item for item in results if item["type"] == "doc"]
        answerable = [item for item in doc_items if item.get("subtype") != "no_answer"]
        no_answer = [item for item in doc_items if item.get("subtype") == "no_answer"]
        param_items = [item for item in results if item["type"] == "param"]
        compliance_items = [item for item in results if item["type"] == "compliance"]

        def ratio(items: list[dict], predicate) -> float:
            subset = [item for item in items if predicate(item) is not None]
            if not subset:
                return 0.0
            return round(sum(1 for item in subset if predicate(item)) / len(subset), 4)

        latencies = sorted(item["latency_ms"] for item in results if item["latency_ms"])
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0

        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "index_version": self.ctx.bundle.version,
            "threshold": self.ctx.settings.score_threshold,
            "mode": {
                "embedding": self.ctx.embedding.name,
                "rerank": self.ctx.reranker.name,
                "vector_store": self.ctx.vector_store.name,
                "llm": self.ctx.llm.model if self.ctx.llm else "extractive",
            },
            "total": len(results),
            "overall": {
                "recall_at_5": ratio(answerable, lambda item: item.get("recall")),
                "mrr_at_5": round(
                    statistics.mean(
                        [1.0 / item["gold_rank"] if item.get("gold_rank") else 0.0 for item in answerable]
                    ), 4
                ) if answerable else 0.0,
                "top1_accuracy": ratio(answerable, lambda item: item.get("top1_hit")),
                "accuracy": ratio(results, lambda item: item.get("correct")),
                "hallucination_rate": round(
                    1 - statistics.mean([item.get("faithfulness", 1.0) for item in answerable]), 4
                ) if answerable else 0.0,
                "citation_rate": ratio(answerable, lambda item: item.get("has_citation")),
                "p95_latency_ms": p95,
                "reject_rate": ratio(doc_items, lambda item: item.get("rejected")),
            },
            "by_type": {
                "doc": {
                    "total": len(doc_items),
                    "recall_at_5": ratio(answerable, lambda item: item.get("recall")),
                    "top1_accuracy": ratio(answerable, lambda item: item.get("top1_hit")),
                    "accuracy": ratio(answerable, lambda item: item.get("correct")),
                    "no_answer_accuracy": ratio(no_answer, lambda item: item.get("correct")),
                },
                "param": {
                    "total": len(param_items),
                    "accuracy": ratio(param_items, lambda item: item.get("correct")),
                },
                "compliance": {
                    "total": len(compliance_items),
                    "accuracy": ratio(compliance_items, lambda item: item.get("correct")),
                },
            },
            "failures": [item for item in results if not item.get("correct")][:20],
            "details": results,
        }

        if include_baseline:
            truth = {item["id"]: item for item in items}
            baseline_hits = 0
            baseline_total = 0
            baseline_mrr = 0.0
            baseline_top1 = 0
            for item in answerable:
                result = self.ctx.retriever.retrieve(item["question"], dense_only=True)
                top_docs = [hit.chunk.doc_id for hit in result.reranked]
                gold_docs = truth.get(item["id"], {}).get("gold_doc_ids", [])
                baseline_total += 1
                if all(doc_id in top_docs for doc_id in gold_docs):
                    baseline_hits += 1
                rank = next((index + 1 for index, doc_id in enumerate(top_docs) if doc_id in gold_docs), 0)
                baseline_mrr += 1.0 / rank if rank else 0.0
                if top_docs and top_docs[0] in gold_docs:
                    baseline_top1 += 1
            report["baseline"] = {
                "label": "纯稠密向量 Top-5 子块（关闭 BM25、父块扩展与精排）",
                "recall_at_5": round(baseline_hits / baseline_total, 4) if baseline_total else 0.0,
                "mrr_at_5": round(baseline_mrr / baseline_total, 4) if baseline_total else 0.0,
                "top1_accuracy": round(baseline_top1 / baseline_total, 4) if baseline_total else 0.0,
                "total": baseline_total,
            }

        self.ctx.settings.eval_report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
