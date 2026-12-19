"""合规判别链路：关键词黑名单（字面）→ 规则模式（变体/暗示）→ LLM 语义判别（兜底）。"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from ..config import Settings
from ..generation.llm import BaseLLM, extract_json
from ..schemas import ComplianceResult
from ..text import normalize

logger = logging.getLogger(__name__)


class ComplianceService:
    def __init__(self, settings: Settings, llm: BaseLLM | None = None) -> None:
        self.settings = settings
        self.llm = llm
        rules = self._load_rules(settings.data_dir / "compliance_rules.json")
        self.blacklist: list[dict] = rules.get("blacklist", [])
        self.patterns: list[dict] = [
            {**item, "compiled": re.compile(item["regex"])} for item in rules.get("patterns", [])
        ]
        self.rewrites: dict[str, str] = rules.get("rewrites", {})

    @staticmethod
    def _load_rules(path: Path) -> dict:
        if not path.exists():
            logger.warning("合规规则文件不存在：%s", path)
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _keyword_hits(self, text: str) -> list[dict]:
        hits: list[dict] = []
        for item in self.blacklist:
            word = item["word"]
            if word and word in text:
                hits.append(
                    {
                        "type": "keyword",
                        "word": word,
                        "category": item.get("category", "违禁词"),
                        "level": item.get("level", "high"),
                        "basis": item.get("basis", ""),
                        "suggestion": item.get("suggestion", ""),
                    }
                )
        return hits

    def _pattern_hits(self, text: str) -> list[dict]:
        hits: list[dict] = []
        for item in self.patterns:
            match = item["compiled"].search(text)
            if match:
                hits.append(
                    {
                        "type": "pattern",
                        "word": match.group(0),
                        "category": item.get("category", "暗示违规"),
                        "level": item.get("level", "high"),
                        "basis": item.get("basis", ""),
                        "suggestion": item.get("suggestion", ""),
                    }
                )
        return hits

    def _llm_judge(self, text: str) -> tuple[str, str] | None:
        if self.llm is None or not self.llm.available:
            return None
        prompt = f"""你是电商平台合规判别器。判断下面这段商品宣传语是否违反《广告法》《反不正当竞争法》及平台规则。

待判别文本：{text}

判定口径：
1. 使用“国家级、最高级、最佳、第一、顶级、绝对”等绝对化用语 → 违规；
2. 普通商品宣称治疗、治愈、根治、无副作用等医疗功效 → 违规；
3. 承诺“100%有效、永久、无效退款”等无法证实的绝对承诺 → 违规；
4. 仅有主观描述、无绝对化承诺 → 合规。

只输出 JSON：{{"verdict":"violation|suspect|pass","reason":"依据","suggestion":"改写建议"}}"""
        try:
            result = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200)
            payload = extract_json(result.text) or {}
            verdict = str(payload.get("verdict", "")).strip()
            if verdict not in {"violation", "suspect", "pass"}:
                return None
            return verdict, str(payload.get("reason") or "LLM 语义判别")
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 合规判别失败：%s", exc)
            return None

    def _rewrite(self, text: str, hits: list[dict]) -> str:
        rewritten = text
        for word, replacement in self.rewrites.items():
            if word in rewritten:
                rewritten = rewritten.replace(word, replacement)
        if rewritten == text and hits:
            top = hits[0]
            return f"建议删除“{top['word']}”等绝对化表述，改为可验证的客观描述。"
        return f"可改写为：{rewritten}"

    @staticmethod
    def _extract_payload(text: str) -> str:
        """从「这句话能不能用：XXX」中取出真正待判定的文案，便于给出精准改写。"""
        for separator in ("：", ":"):
            if separator in text:
                payload = text.split(separator, 1)[1].strip()
                if len(payload) >= 4:
                    return payload
        return text.strip()

    def check(self, text: str) -> ComplianceResult:
        normalized = normalize(text)
        payload = self._extract_payload(text)
        hits = self._keyword_hits(normalized) + self._pattern_hits(normalized)
        if hits:
            level = "violation" if any(hit["level"] == "high" for hit in hits) else "suspect"
            basis = "；".join(sorted({hit["basis"] for hit in hits if hit["basis"]}))
            reason = f"命中 {len(hits)} 处违规表述（{hits[0]['category']}）" + (f"，依据：{basis}" if basis else "")
            return ComplianceResult(
                verdict=level,
                hits=hits,
                reason=reason,
                suggestion=self._rewrite(payload, hits),
            )

        judge = self._llm_judge(normalized)
        if judge and judge[0] in {"violation", "suspect"}:
            return ComplianceResult(
                verdict=judge[0],
                hits=[{"type": "semantic", "word": "", "category": "语义暗示", "level": "mid", "basis": "广告法第九条", "suggestion": ""}],
                reason=judge[1],
                suggestion="按保守策略：疑似违规先拒答，转人工复核后再使用。",
            )
        return ComplianceResult(verdict="pass", hits=[], reason="关键词与语义判别均未发现违规表述", suggestion="")

    @staticmethod
    def render_answer(result: ComplianceResult) -> str:
        if result.verdict == "violation":
            words = "、".join(dict.fromkeys(hit["word"] for hit in result.hits if hit["word"]))
            return (
                f"**判定：违规，已拒答**\n\n命中违规表述：{words}\n\n依据：{result.reason}\n\n"
                f"{result.suggestion}\n\n本问题不进入生成环节，已转人工复核。"
            )
        if result.verdict == "suspect":
            return (
                f"**判定：疑似违规，按保守策略拒答**\n\n{result.reason}\n\n"
                f"{result.suggestion}\n\n请人工确认后再发布，避免合规风险。"
            )
        return "**判定：未发现违规表述**\n\n" + result.reason
