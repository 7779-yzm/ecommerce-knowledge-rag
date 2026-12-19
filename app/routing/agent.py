"""路由 Agent：多轮指代消解 + 四路业务意图分类（LLM 决策，规则兜底）。"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..generation.llm import BaseLLM, extract_json
from ..text import normalize

logger = logging.getLogger(__name__)

ROUTE_LABELS = {
    "chitchat": "通用/闲聊",
    "param": "商品规格参数",
    "compliance": "平台规则/合规",
    "doc": "文档类知识",
}

PRONOUN = re.compile(r"(它|这款|这个|那个|该商品|这台|那台|上述|上面这个|该款)")
GREETING = re.compile(r"^(你好|您好|hi|hello|在吗|在不在|谢谢|感谢|再见|你是谁|你能做什么|早上好|晚上好)[!！。,.，\s]*$")
COMPLIANCE_HINT = re.compile(
    r"(违规|违不违|能不能说|能不能用|可不可以写|可以这么写|能这么写|广告法|极限词|绝对化|敏感词|禁售|"
    "能不能宣传|这样宣传|宣传语|广告词|文案|判违规|合规|能不能发)"
)
PARAM_HINT = re.compile(r"(参数|规格|多大|多重|多厚|多少毫安|几核|刷新率|分辨率|像素|内存|运存|存储|容量|电池|屏幕|重量|尺寸|处理器|芯片|防水|保修期|上市时间|充电功率)")
DOC_HINT = re.compile(r"(怎么|如何|多久|几天|流程|规则|政策|标准|时效|条件|能不能退|可以退|拒收|赔付|价保|发票|积分|优惠券|预售|运费)")
PRICE_HINT = re.compile(r"(多少钱|价格|售价|便宜|贵不贵)")
DOMAIN_HINT = re.compile(
    r"(退货|退款|换货|售后|发货|物流|快递|运费|包邮|发票|价保|优惠券|积分|定金|预售|保修|三包|"
    "生鲜|跨境|保税|赠品|会员|违规|合规|广告|禁售|客服|投诉|赔付|签收|破损|订单|无理由|商品|"
    "包装|完好|拆封|拆开|验货|质量|正品|假货|宣传|规则|政策|标准|时效|期限|条件|规定|责任)"
)


@dataclass
class SessionState:
    last_sku_id: str | None = None
    last_sku_name: str | None = None
    last_route: str = ""
    last_query: str = ""
    turns: list[dict[str, str]] = field(default_factory=list)


class SessionMemory:
    """进程内会话记忆；生产可替换为 Redis，接口保持一致。"""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._states: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        return self._states.setdefault(session_id, SessionState())

    def append(self, session_id: str, role: str, content: str) -> None:
        state = self.get(session_id)
        state.turns.append({"role": role, "content": content})
        state.turns = state.turns[-self.max_turns * 2 :]

    def reset(self, session_id: str) -> None:
        self._states.pop(session_id, None)


class RouterAgent:
    def __init__(
        self,
        settings: Settings,
        llm: BaseLLM | None,
        sku_alias: dict[str, list[str]],
        param_alias: dict[str, list[str]],
        memory: SessionMemory | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.sku_alias = sku_alias
        self.param_alias = param_alias
        self.memory = memory or SessionMemory(settings.max_history_turns)
        self.compliance_words = self._load_compliance_words(settings.data_dir / "compliance_rules.json")

    @staticmethod
    def _load_compliance_words(path: Path) -> list[str]:
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return [str(item.get("word", "")) for item in payload.get("blacklist", []) if item.get("word")]

    # ---------- 指代消解 ----------
    def detect_sku(self, query: str) -> tuple[str | None, str | None]:
        text = normalize(query).replace(" ", "")
        best: tuple[int, str] | None = None
        for sku_id, aliases in self.sku_alias.items():
            for alias in aliases:
                alias_norm = normalize(alias).replace(" ", "")
                if alias_norm and alias_norm in text:
                    if best is None or len(alias_norm) > best[0]:
                        best = (len(alias_norm), sku_id)
        if best is None:
            return None, None
        return best[1], self.sku_display(best[1])

    def sku_display(self, sku_id: str) -> str:
        aliases = self.sku_alias.get(sku_id, [])
        return aliases[0] if aliases else sku_id

    def resolve_query(self, query: str, state: SessionState) -> str:
        resolved = query.strip()
        has_pronoun = bool(PRONOUN.search(resolved))
        if has_pronoun and state.last_sku_name:
            resolved = PRONOUN.sub(state.last_sku_name, resolved, count=1)
            return resolved
        # 「内存多大」这类省略主语的追问，用上一轮商品补齐
        if state.last_sku_name and PARAM_HINT.search(resolved) and not self.detect_sku(resolved)[0]:
            if len(resolved) <= 16 or resolved.startswith(("那", "还", "另外")):
                return f"{state.last_sku_name} {resolved}"
        return resolved

    # ---------- 意图分类 ----------
    def _rule_route(self, query: str) -> tuple[str, float, str]:
        text = normalize(query)
        param_hits = PARAM_HINT.findall(text)
        compliance_hits = COMPLIANCE_HINT.findall(text)
        doc_hits = DOC_HINT.findall(text)
        sku_id, _ = self.detect_sku(query)
        is_greeting = bool(GREETING.match(text.strip()))

        if is_greeting:
            return "chitchat", 0.95, "命中问候/寒暄模板"
        if compliance_hits:
            return "compliance", 0.9, f"命中合规意图词：{'/'.join(sorted(set(compliance_hits)))}"
        if param_hits and (sku_id or PRICE_HINT.search(text) or len(param_hits) >= 1):
            if sku_id or re.search(r"(iphone|小米|华为|redmi|macbook|戴森|美的|海尔)", text):
                return (
                    "param",
                    0.92,
                    f"参数意图词 {'/'.join(sorted(set(param_hits)))} + 已识别商品",
                )
        if PRICE_HINT.search(text) and sku_id:
            return "param", 0.75, "价格类问题转参数库/商品资料"
        if param_hits and not doc_hits:
            return "param", 0.7, f"参数意图词 {'/'.join(sorted(set(param_hits)))}"
        if doc_hits or DOMAIN_HINT.search(text) or sku_id:
            reason = "命中售后/规则类意图词" if (doc_hits or DOMAIN_HINT.search(text)) else "识别到商品但无参数诉求，走文档检索"
            return "doc", 0.8, reason
        if re.search(r"(你们|公司|仓库|老板|营收|收入|供应商|加盟|员工|总部|办公地址|客服电话|分期|快递员)", text):
            # 属于企业相关但知识库未覆盖的问题：走文档链路，由阈值拒答兜底
            return "doc", 0.55, "企业相关但未命中具体规则词，交由检索与阈值判断"
        ad_hits = [word for word in self.compliance_words if word in text]
        if len(ad_hits) >= 2 and len(text) <= 60:
            return "compliance", 0.82, f"文案直检：命中 {len(ad_hits)} 个高风险词"
        if (
            re.search(r"(这款|本产品|本品|产品采用|采用.{0,6}材质|效果|面料|成分|配方)", text)
            and len(text) <= 60
            and not re.search(r"(怎么|如何|多久|多少|哪|吗|呢|？|\?)", text)
        ):
            # 用户直接粘贴一段商品描述，按合规自检处理（合规通过时再回落到规则检索）
            return "compliance", 0.7, "文案直检：疑似商品描述文案"
        return "chitchat", 0.55, "未命中业务词，按通用问题处理"

    def _llm_route(self, query: str, state: SessionState) -> tuple[str, float, str] | None:
        if self.llm is None or not self.llm.available:
            return None
        history = "\n".join(f"{turn['role']}: {turn['content']}" for turn in state.turns[-4:]) or "（无）"
        prompt = f"""你是电商企业知识库问答系统的路由节点，只做意图分类，不回答业务问题。

可选路由：
- chitchat：问候、闲聊、与电商业务无关的问题
- param：询问某个具体商品的规格参数（内存/屏幕/重量/电池/像素等）
- compliance：判断某句宣传语、商品描述是否违规（广告法、极限词、禁售）
- doc：售后政策、退货退款、物流运费、发票、价保、活动规则、客服话术等文档类问题

对话历史：
{history}

用户问题：{query}

只输出 JSON：{{"route":"chitchat|param|compliance|doc","resolved_query":"补全指代后的完整问题","confidence":0.0-1.0,"reason":"一句话理由"}}"""
        try:
            result = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200)
            payload = extract_json(result.text)
            if not payload:
                return None
            route = str(payload.get("route", "")).strip()
            if route not in ROUTE_LABELS:
                return None
            resolved = str(payload.get("resolved_query") or query).strip()
            confidence = float(payload.get("confidence") or 0.7)
            reason = str(payload.get("reason") or "LLM 语义分类")
            return route, confidence, reason + f"；消解后：{resolved}"
        except Exception as exc:  # noqa: BLE001 - 路由失败必须能兜底
            logger.warning("LLM 路由失败：%s", exc)
            return None

    def route(self, query: str, session_id: str) -> dict:
        state = self.memory.get(session_id)
        resolved = self.resolve_query(query, state)
        rule_route, rule_conf, rule_reason = self._rule_route(resolved)

        route, confidence, reason, method = rule_route, rule_conf, rule_reason, "rule"
        if self.llm is not None and self.llm.available:
            llm_result = self._llm_route(resolved, state)
            if llm_result is not None:
                llm_route, llm_conf, llm_reason = llm_result
                # 规则置信度高时保留规则判断，避免模型抖动；否则采纳模型结果
                if rule_conf < 0.85 or llm_route == rule_route:
                    route, confidence, reason = llm_route, llm_conf, llm_reason
                    method = "llm" if llm_route != rule_route else "llm+rule"
                else:
                    confidence = max(rule_conf, llm_conf)
                    method = "rule(高置信度优先)"

        sku_id, sku_name = self.detect_sku(resolved)
        if sku_id:
            state.last_sku_id = sku_id
            state.last_sku_name = sku_name
        state.last_route = route
        state.last_query = resolved
        self.memory.append(session_id, "user", query)

        return {
            "route": route,
            "resolved_query": resolved,
            "confidence": round(confidence, 2),
            "reason": reason,
            "method": method,
            "sku_id": sku_id,
            "sku_name": sku_name,
        }


def load_alias(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): [str(item) for item in value] for key, value in payload.items()}
