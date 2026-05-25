"""硬编码 stub LLM 客户端，仅在未配置 API Key 时使用。"""

from __future__ import annotations


class LocalLLMClient:
    """硬编码 stub，仅在未配置 API Key 时使用。"""

    def generate(self, messages, system_prompt=None, max_tokens=None, temperature=None) -> str:
        _ = (messages, system_prompt, max_tokens, temperature)
        return "嗯~我在呢。想先聊聊家人、游戏，还是今天的心情？"