"""LLM 客户端配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    """LLM 连接配置，从环境变量读取。"""

    base_url: str = "https://api-inference.modelscope.cn/v1"
    api_key: str = ""
    model: str = "MiniMax/MiniMax-M2.5"
    max_tokens: int = 256
    temperature: float = 0.7

    @classmethod
    def from_env(cls) -> LLMConfig:
        """从环境变量构建配置。"""
        return cls(
            api_key=os.getenv("AIMISI_LLM_API_KEY", ""),
            base_url=os.getenv("AIMISI_LLM_BASE_URL", cls.base_url),
            model=os.getenv("AIMISI_LLM_MODEL", cls.model),
            max_tokens=int(os.getenv("AIMISI_LLM_MAX_TOKENS", str(cls.max_tokens))),
            temperature=float(os.getenv("AIMISI_LLM_TEMPERATURE", str(cls.temperature))),
        )

    def validate(self) -> None:
        """校验配置，api_key 为空时抛出 ValueError。"""
        if not self.api_key:
            raise ValueError(
                "AIMISI_LLM_API_KEY 未设置。"
                "请设置环境变量或在 .env 文件中配置。"
            )
