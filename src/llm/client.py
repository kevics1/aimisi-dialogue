"""基于 LangChain 的 LLM 客户端，兼容 ModelScope API。"""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.llm.config import LLMConfig

logger = logging.getLogger(__name__)

# 角色映射：项目内部 role → LangChain role
_ROLE_MAP = {
    "user": "human",
    "assistant": "ai",
    "player": "human",
    "npc": "ai",
}


class LangChainLLMClient:
    """LLM 客户端，使用 LangChain ChatOpenAI 连接 ModelScope API。

    提供 generate()（非流式）和 stream()（流式）两个方法，
    generate() 与 DialogueEngine 的现有接口完全一致。
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig.from_env()
        self._config.validate()

        self._chat = ChatOpenAI(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            model=self._config.model,
            max_tokens=self._config.max_tokens,
            temperature=self._config.temperature,
        )
        self._streaming_chat = ChatOpenAI(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            model=self._config.model,
            max_tokens=self._config.max_tokens,
            temperature=self._config.temperature,
            streaming=True,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """非流式生成，返回完整回复文本。

        接口与 DialogueEngine 现有调用一致。
        """
        lc_messages = self._build_messages(messages, system_prompt)
        kwargs: dict[str, Any] = {}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature

        try:
            response = self._chat.invoke(lc_messages, **kwargs)
            content = response.content
            if not content or not str(content).strip():
                raise RuntimeError("LLM 返回了空回复")
            return str(content).strip()
        except Exception as exc:
            logger.error("LLM generate 失败: %s", exc)
            raise

    def stream(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Generator[str, None, None]:
        """流式生成，逐 token yield 回复文本。"""
        lc_messages = self._build_messages(messages, system_prompt)
        kwargs: dict[str, Any] = {}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature

        try:
            for chunk in self._streaming_chat.stream(lc_messages, **kwargs):
                if chunk.content:
                    yield str(chunk.content)
        except Exception as exc:
            logger.error("LLM stream 失败: %s", exc)
            raise

    @staticmethod
    def _build_messages(
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
    ) -> list:
        """将 dict 消息转为 LangChain Message 对象。

        system_prompt 前置为 SystemMessage；
        player/npc role 映射为 human/ai。
        """
        lc_messages: list = []
        if system_prompt:
            lc_messages.append(SystemMessage(content=system_prompt))

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            lc_role = _ROLE_MAP.get(role, "human")

            if lc_role == "human":
                lc_messages.append(HumanMessage(content=content))
            elif lc_role == "ai":
                lc_messages.append(AIMessage(content=content))
            elif role == "system":
                lc_messages.append(SystemMessage(content=content))

        return lc_messages

    @property
    def config(self) -> LLMConfig:
        return self._config