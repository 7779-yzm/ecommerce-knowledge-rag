"""大模型接入：OpenAI 兼容协议（DashScope/Qwen、vLLM、Ollama 均可），未配置密钥时返回 None。"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass

from ..config import Settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_ms: int


class BaseLLM:
    name: str = "base"
    model: str = ""

    @property
    def available(self) -> bool:
        return True

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int = 1024) -> LLMResult:
        raise NotImplementedError


class OpenAICompatibleLLM(BaseLLM):
    """通过 OpenAI 兼容接口调用 Qwen / 本地 vLLM 等推理服务。"""

    name = "openai-compatible"

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI  # 延迟导入，避免无依赖时启动失败

        self.settings = settings
        self.model = settings.llm_model
        self.client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
        )

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int = 1024) -> LLMResult:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens,
        )
        content = (response.choices[0].message.content or "").strip()
        return LLMResult(
            text=content,
            provider=self.name,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


def build_llm(settings: Settings) -> BaseLLM | None:
    """只有显式配置了 API Key 才启用真实模型，避免静默使用假回答。"""
    provider = settings.llm_provider.lower()
    if provider in {"none", "off", "disabled"} or not settings.llm_api_key:
        logger.info("未配置 LLM_API_KEY，生成环节使用抽取式生成器（可用，但不冒充大模型）")
        return None
    try:
        return OpenAICompatibleLLM(settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM 初始化失败（%s），回退到抽取式生成器", exc)
        return None


def extract_json(text: str) -> dict | None:
    """从模型输出中提取第一个 JSON 对象，兼容 ```json 包裹与前后噪声。"""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            candidate = text[start : end + 1]
    if candidate is None:
        return None
    try:
        payload = json.loads(candidate)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None
