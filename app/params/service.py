"""商品参数查询链路：槽位填充 → 预设 SQL 模板 + 白名单校验 → 参数化执行 → 精确值返回。"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from ..config import Settings
from ..generation.llm import BaseLLM, extract_json
from ..schemas import ParamResult
from ..text import normalize
from .repository import BaseParamRepository

logger = logging.getLogger(__name__)

# 预设模板：结构写死，只允许填充两个参数，杜绝模型自由生成 SQL
SQL_TEMPLATE = (
    "SELECT param_value, unit, update_time, source_url FROM product_params "
    "WHERE sku_id = ? AND param_name = ?"
)
SQL_WHITELIST = re.compile(
    r"^SELECT param_value, unit, update_time, source_url FROM product_params WHERE sku_id = \? AND param_name = \?$"
)


class ParamService:
    def __init__(
        self,
        settings: Settings,
        repository: BaseParamRepository,
        sku_alias: dict[str, list[str]],
        param_alias: dict[str, list[str]],
        llm: BaseLLM | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.sku_alias = sku_alias
        self.param_alias = param_alias
        self.llm = llm
        self._alias_pairs = sorted(
            ((alias, canonical) for canonical, aliases in param_alias.items() for alias in aliases),
            key=lambda item: len(item[0]),
            reverse=True,
        )

    # ---------- 槽位填充 ----------
    def _rule_slots(self, query: str) -> tuple[str | None, list[str]]:
        text = normalize(query).replace(" ", "")
        sku_id = None
        best_alias_len = 0
        for candidate, aliases in self.sku_alias.items():
            for alias in aliases:
                alias_norm = normalize(alias).replace(" ", "")
                if alias_norm and alias_norm in text and len(alias_norm) > best_alias_len:
                    sku_id, best_alias_len = candidate, len(alias_norm)
        params: list[str] = []
        for alias, canonical in self._alias_pairs:
            if canonical in params:
                continue
            if normalize(alias).replace(" ", "") in text:
                params.append(canonical)
        return sku_id, params[:3]

    def _llm_slots(self, query: str, allowed_params: list[str], skus: list[dict]) -> tuple[str | None, str | None]:
        if self.llm is None or not self.llm.available:
            return None, None
        sku_lines = "\n".join(f"- {item['sku_id']}：{item['sku_name']}" for item in skus)
        prompt = f"""你是电商参数查询的槽位抽取器，只输出 JSON，不要解释。

可选 SKU：
{sku_lines}

可选参数名：
{'、'.join(allowed_params)}

用户问题：{query}

要求：从问题中抽取 sku_id 和 param_name，必须来自上面的候选；无法确定则填 null。
输出格式：{{"sku_id":"...","param_name":"..."}}"""
        try:
            result = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120)
            payload = extract_json(result.text) or {}
            sku_id = payload.get("sku_id")
            param_name = payload.get("param_name")
            if sku_id not in {item["sku_id"] for item in skus}:
                sku_id = None
            if param_name not in allowed_params:
                param_name = None
            return sku_id, param_name
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 槽位抽取失败：%s", exc)
            return None, None

    # ---------- 执行 ----------
    def _execute(self, sku_id: str, param_name: str) -> dict | None:
        sql = SQL_TEMPLATE
        if not SQL_WHITELIST.fullmatch(sql):
            raise ValueError("SQL 未通过白名单校验")
        if not re.fullmatch(r"[A-Za-z0-9\-_]+", sku_id) or not re.fullmatch(r"[\u4e00-\u9fa5A-Za-z0-9]+", param_name):
            raise ValueError("槽位值未通过字符白名单校验")
        rows = self.repository.execute_template(sql, (sku_id, param_name))
        return rows[0] if rows else None

    def lookup(self, query: str) -> ParamResult:
        skus = self.repository.list_skus()
        allowed_params = self.repository.param_names()
        sku_id, param_names = self._rule_slots(query)
        method = "rule"
        if (sku_id is None or not param_names) and self.llm is not None:
            llm_sku, llm_param = self._llm_slots(query, allowed_params, skus)
            sku_id = sku_id or llm_sku
            if not param_names and llm_param:
                param_names = [llm_param]
            method = "llm" if llm_sku or llm_param else "rule"

        sku = next((item for item in skus if item["sku_id"] == sku_id), None)
        if sku_id is None:
            return ParamResult(
                status="clarify",
                message="需要先确认具体商品。请补充型号，例如：" + "、".join(item["sku_name"] for item in skus[:3]),
                candidates=[item["sku_name"] for item in skus],
                sql=SQL_TEMPLATE,
            )
        if not param_names:
            available = [row["param_name"] for row in self.repository.list_params(sku_id)]
            return ParamResult(
                sku_id=sku_id,
                sku_name=sku["sku_name"] if sku else sku_id,
                status="missing",
                message="未识别到要查询的参数名。该商品已录入：" + "、".join(available),
                sql=SQL_TEMPLATE,
            )

        items: list[dict[str, str]] = []
        for param_name in param_names:
            row = self._execute(sku_id, param_name)
            if row is None:
                continue
            items.append(
                {
                    "param_name": param_name,
                    "param_value": str(row["param_value"]),
                    "unit": row.get("unit") or "",
                    "update_time": str(row.get("update_time") or ""),
                }
            )

        if not items:
            available = [item["param_name"] for item in self.repository.list_params(sku_id)]
            return ParamResult(
                sku_id=sku_id,
                sku_name=sku["sku_name"] if sku else sku_id,
                param_name="、".join(param_names),
                status="missing",
                message=f"该参数未录入。{sku['sku_name'] if sku else sku_id} 已录入的参数有：" + "、".join(available),
                sql=SQL_TEMPLATE,
            )

        names = "、".join(item["param_name"] for item in items)
        values = "；".join(f"{item['param_value']}{item['unit']}" for item in items)
        return ParamResult(
            sku_id=sku_id,
            sku_name=sku["sku_name"] if sku else sku_id,
            param_name=names,
            param_value=values,
            unit="",
            update_time=items[0]["update_time"],
            status="ok",
            message=f"槽位填充方式：{method}；命中 {len(items)} 个参数",
            items=items,
            sql=SQL_TEMPLATE,
        )

    def render_answer(self, result: ParamResult) -> str:
        if result.status == "ok":
            if result.items:
                detail = "；".join(f"{item['param_name']} **{item['param_value']}{item['unit']}**" for item in result.items)
            else:
                detail = f"{result.param_name} **{result.param_value}**"
            return (
                f"{result.sku_name} 的{detail}"
                f"（数据更新时间 {result.update_time}）。该结果来自商品参数库精确匹配，不经过向量检索。"
            )
        return result.message


def load_aliases(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): [str(item) for item in value] for key, value in payload.items()}
