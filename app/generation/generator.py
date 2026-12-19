"""答案生成：Prompt 强约束 / 引用绑定 / 多来源矛盾按生效日期取新 / 抽取式兜底。

两种模式共用同一套引用与拒答约束：
- llm：调用已配置的 Qwen 等模型，生成后可校验引用编号，缺失则回填依据列表；
- extractive：无模型环境下的确定性生成，按查询覆盖度为句子打分并绑定来源，
  用于保证链路、引用、评测都能真实跑通，界面上会明确标注当前模式。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from ..config import Settings
from ..models import RetrievalHit
from ..schemas import Citation
from ..text import split_sentences, tokenize
from .llm import BaseLLM

logger = logging.getLogger(__name__)

# 问题类型 → 答案句线索：问时间找「起算/日内」，问责任找「承担」，问赔付找「比例/全额」
ANSWER_CUES = [
    (r"(哪天|什么时候|开始算|起算|计算)", r"(起算|开始|次日起|之日起|当日|生效|为准)"),
    (r"(多久|几天|时限|期限)", r"(日内|小时内|工作日内|之内|天内|个月|年)"),
    (r"(谁承担|谁出|由谁)", r"(承担|由消费者|由商家|由平台)"),
    (r"(怎么赔|赔付|赔偿|补偿)", r"(赔付|赔偿|退款|比例|补发|全额)"),
    (r"(怎么处理|怎么办|如何处理)", r"(扣除|承担|退回|补发|作废|红冲|拒绝|退款|换货|退货|修理)"),
    (r"(能拒|直接拒|能否拒)", r"(确认|证据|不得拒绝|仍应|支持退货)"),
]


@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    mode: str = "extractive"
    conflict_note: str = ""


class AnswerGenerator:
    def __init__(self, settings: Settings, llm: BaseLLM | None, lexicon: set[str], idf: dict[str, float]) -> None:
        self.settings = settings
        self.llm = llm
        self.lexicon = lexicon
        self.idf = idf

    # ---------- 引用 ----------
    @staticmethod
    def build_citations(hits: list[RetrievalHit]) -> list[Citation]:
        citations: list[Citation] = []
        for index, hit in enumerate(hits, start=1):
            snippet = re.sub(r"\s+", " ", hit.parent.text).strip()
            citations.append(
                Citation(
                    index=index,
                    doc_id=hit.chunk.doc_id,
                    doc_name=hit.chunk.doc_name,
                    page=hit.chunk.page,
                    source_url=hit.chunk.source_url,
                    snippet=snippet[:180] + ("…" if len(snippet) > 180 else ""),
                )
            )
        return citations

    # ---------- 矛盾消解 ----------
    def resolve_conflicts(self, hits: list[RetrievalHit]) -> tuple[list[RetrievalHit], str]:
        by_category: dict[str, list[RetrievalHit]] = {}
        for hit in hits:
            by_category.setdefault(hit.chunk.category, []).append(hit)

        kept: list[RetrievalHit] = []
        notes: list[str] = []
        for category, group in by_category.items():
            doc_ids = {hit.chunk.doc_id for hit in group}
            if len(doc_ids) <= 1:
                kept.extend(group)
                continue
            ordered = sorted(group, key=lambda item: item.chunk.effective_date, reverse=True)
            newest = ordered[0]
            for older in ordered[1:]:
                overlap = self._overlap(newest.parent.text, older.parent.text)
                if overlap > 0.45:
                    notes.append(
                        f"《{newest.chunk.doc_name}》（{newest.chunk.effective_date}）与"
                        f"《{older.chunk.doc_name}》（{older.chunk.effective_date}）在「{category}」上存在冲突，"
                        f"已按最新生效日期采用前者"
                    )
                else:
                    kept.append(older)
            kept.append(newest)
        kept.sort(key=lambda item: item.rerank_score, reverse=True)
        return kept, "；".join(notes)

    def _overlap(self, left: str, right: str) -> float:
        left_tokens = set(tokenize(left, self.lexicon))
        right_tokens = set(tokenize(right, self.lexicon))
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)

    # ---------- LLM 生成 ----------
    def _llm_generate(self, query: str, hits: list[RetrievalHit], citations: list[Citation], conflict_note: str) -> GenerationResult | None:
        if self.llm is None or not self.llm.available:
            return None
        blocks = []
        for citation, hit in zip(citations, hits):
            blocks.append(
                f"[{citation.index}] 《{citation.doc_name}》第{citation.page}页（版本 {hit.chunk.version}，"
                f"生效日期 {hit.chunk.effective_date or '未标注'}）\n{hit.parent.text}"
            )
        system = (
            "你是电商企业知识库客服助手。回答必须严格依据【参考资料】，不得使用资料以外的知识。\n"
            "规则：\n"
            "1) 每条结论句末尾标注引用编号，如 [1]；\n"
            "2) 资料之间冲突时采用生效日期较新的版本，并说明存在版本差异；\n"
            "3) 资料不足以回答时，直接回答“根据现有资料无法回答该问题”，不要编造；\n"
            "4) 回答控制在 200 字以内，先说结论再给依据。"
        )
        user = "【参考资料】\n" + "\n\n".join(blocks) + f"\n\n【问题】{query}"
        try:
            result = self.llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=800,
            )
            answer = result.text.strip()
            if not answer:
                return None
            answer = self._sanitize_citations(answer, citations)
            if conflict_note:
                answer = f"{answer}\n\n> 版本提示：{conflict_note}。"
            return GenerationResult(answer=answer, citations=citations, mode=f"llm:{result.model}", conflict_note=conflict_note)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 生成失败，回退抽取式：%s", exc)
            return None

    @staticmethod
    def _sanitize_citations(answer: str, citations: list[Citation]) -> str:
        valid = {citation.index for citation in citations}
        answer = re.sub(
            r"\[(\d+)\]",
            lambda match: match.group(0) if int(match.group(1)) in valid else "",
            answer,
        )
        if not re.search(r"\[\d+\]", answer):
            refs = "\n".join(f"[{item.index}] 《{item.doc_name}》第{item.page}页" for item in citations[:3])
            answer = f"{answer}\n\n依据：\n{refs}"
        return answer

    # ---------- 抽取式生成 ----------
    def _sentence_candidates(self, query: str, hits: list[RetrievalHit]) -> list[tuple[float, int, int, str]]:
        from ..text import expand_tokens

        query_tokens = expand_tokens(tokenize(query, self.lexicon))
        unique = set(query_tokens)
        total_idf = sum(self.idf.get(token, 1.0) for token in unique) or 1.0
        asks_fact = bool(
            re.search(r"(哪天|什么时候|多久|几天|多少|几|时限|期限|比例|标准|条件|材料|流程|赔付|补偿|扣几|退多少)", query)
        )
        active_cues = [target for trigger, target in ANSWER_CUES if re.search(trigger, query)]
        scored: list[tuple[float, int, int, str]] = []
        for order, hit in enumerate(hits):
            for position, sentence in enumerate(split_sentences(hit.parent.text)):
                stripped = sentence.strip()
                if len(stripped) < 10:
                    continue
                # 原始 Markdown 表格行不适合直接进答案，行级描述已在入库时补齐
                if "|" in stripped:
                    continue
                if stripped.endswith(("：", ":")) or stripped.startswith(("如下", "表格行级说明")):
                    continue
                sentence_tokens = set(tokenize(stripped, self.lexicon))
                hit_idf = sum(self.idf.get(token, 1.0) for token in unique if token in sentence_tokens)
                coverage = hit_idf / total_idf
                score = coverage * 0.72 + hit.rerank_score * 0.28
                has_number = bool(re.search(r"\d", stripped))
                if asks_fact:
                    # 问「哪天/多久/多少」时，带具体数值或时间单位的句子才是答案句
                    score *= 1.3 if has_number else 0.55
                    if re.search(r"(日|小时|工作日|个月|年|%|元|克|英寸|毫安|瓦)", stripped):
                        score += 0.05
                elif has_number:
                    score += 0.04
                if any(re.search(target, stripped) for target in active_cues):
                    # 答案类型对齐：问时间就优先含「起算/日内」的句子，问责任就优先含「承担」的句子
                    score *= 1.8
                if len(stripped) > 120:
                    score -= 0.03
                scored.append((score, order, position, stripped))
        return scored

    def _extractive_generate(self, query: str, hits: list[RetrievalHit], citations: list[Citation], conflict_note: str) -> GenerationResult:
        # 只让与 Top-1 分数接近的文档参与答案拼装，避免弱相关文档稀释答案
        top_score = hits[0].rerank_score if hits else 0.0
        cutoff = max(self.settings.score_threshold * 0.9, top_score * 0.85)
        focus_pairs = [(index, hit) for index, hit in enumerate(hits) if hit.rerank_score >= cutoff] or [(0, hits[0])]
        focus_hits = [hit for _, hit in focus_pairs]
        raw_candidates = self._sentence_candidates(query, focus_hits)
        scored = [(score, focus_pairs[order][0], position, sentence) for score, order, position, sentence in raw_candidates]
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored or scored[0][0] < 0.24:
            return GenerationResult(
                answer="根据现有资料无法回答该问题，建议补充更具体的商品或规则信息。",
                citations=citations[:1],
                mode="extractive",
                conflict_note=conflict_note,
            )

        selected: list[tuple[float, int, int, str]] = []
        per_doc: dict[int, int] = {}
        list_like = bool(re.search(r"(哪些|有哪些|包括|包含|清单)", query))
        multi_aspect = bool(re.search(r"(和|与|分别|以及|还有)", query))
        active_cues = [target for trigger, target in ANSWER_CUES if re.search(trigger, query)]
        # 单一事实型问题保留 3 句、多跳与列举型保留 4 句
        limit = 4 if list_like else 3
        floor = max(0.24, scored[0][0] * (0.72 if (list_like or multi_aspect) else 0.8))
        if active_cues and not list_like and not multi_aspect:
            # 问时间/责任/赔付时，只保留答案类型匹配的句子，避免把相邻条款一起带出
            matched = [item for item in scored if any(re.search(target, item[3]) for target in active_cues)]
            matched = [item for item in matched if item[0] >= floor * 0.75]
            if matched:
                scored = matched
                limit = 3

        if list_like:
            # 「哪些商品/包含哪些」这类列举型问题，优先保留表格行级描述
            for candidate in [item for item in scored if item[3].startswith("该行数据：")][:3]:
                selected.append(candidate)
                per_doc[candidate[1]] = per_doc.get(candidate[1], 0) + 1

        for candidate in scored:
            score, order, position, sentence = candidate
            if score < floor:
                break
            if len(selected) >= limit:
                break
            if per_doc.get(order, 0) >= 2:
                continue
            if any(sentence[:20] == item[3][:20] for item in selected):
                continue
            selected.append(candidate)
            per_doc[order] = per_doc.get(order, 0) + 1

        # 多跳兜底：如果答案只覆盖了一个文档，而检索确实命中了多个高相关文档，
        # 再补一条次高文档的最佳句，保证「和/分别/区别」类问题能同时给出两方依据
        covered = {item[1] for item in selected}
        if len(covered) < 2 and len(focus_pairs) >= 2:
            for candidate in scored:
                if candidate[1] not in covered and candidate[0] >= floor * 0.9:
                    selected.append(candidate)
                    break

        selected.sort(key=lambda item: (item[1], item[2]))
        parts: list[str] = []
        used_orders: set[int] = set()
        for _, order, _, sentence in selected:
            clean = sentence.strip().rstrip("。；")
            parts.append(f"{clean}[{order + 1}]。")
            used_orders.add(order)
        body = "".join(parts)
        answer = f"根据知识库相关规定：{body}"
        if conflict_note:
            answer += f"\n\n> 版本提示：{conflict_note}。"
        return GenerationResult(
            answer=answer,
            citations=[citation for citation in citations if citation.index - 1 in used_orders],
            mode="extractive",
            conflict_note=conflict_note,
        )

    def generate(self, query: str, hits: list[RetrievalHit]) -> GenerationResult:
        kept, conflict_note = self.resolve_conflicts(hits)
        citations = self.build_citations(kept)
        result = self._llm_generate(query, kept, citations, conflict_note)
        if result is not None:
            return result
        return self._extractive_generate(query, kept, citations, conflict_note)
