"""LLM 客户端模块。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.client import LangChainLLMClient
    from src.llm.config import LLMConfig

from src.llm.stub import LocalLLMClient

__all__ = ["LangChainLLMClient", "LLMConfig", "LocalLLMClient"]


def __getattr__(name: str):
    if name == "LangChainLLMClient":
        from src.llm.client import LangChainLLMClient
        return LangChainLLMClient
    if name == "LLMConfig":
        from src.llm.config import LLMConfig
        return LLMConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")