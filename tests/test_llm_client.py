"""LLM 客户端单元测试。"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from src.llm.config import LLMConfig
from src.llm.client import LangChainLLMClient


class TestLLMConfig:
    def test_from_env_reads_api_key(self):
        with patch.dict(os.environ, {"AIMISI_LLM_API_KEY": "test-key"}):
            config = LLMConfig.from_env()
            assert config.api_key == "test-key"

    def test_from_env_default_values(self):
        with patch.dict(os.environ, {}, clear=False):
            # Remove any existing env vars
            env = {k: v for k, v in os.environ.items() if not k.startswith("AIMISI_LLM_")}
            with patch.dict(os.environ, env, clear=True):
                config = LLMConfig.from_env()
                assert config.api_key == ""
                assert config.base_url == "https://api-inference.modelscope.cn/v1"
                assert config.model == "MiniMax/MiniMax-M2.5"
                assert config.max_tokens == 256
                assert config.temperature == 0.7

    def test_from_env_custom_values(self):
        env = {
            "AIMISI_LLM_API_KEY": "my-key",
            "AIMISI_LLM_BASE_URL": "https://custom.api.com/v1",
            "AIMISI_LLM_MODEL": "custom-model",
            "AIMISI_LLM_MAX_TOKENS": "512",
            "AIMISI_LLM_TEMPERATURE": "0.9",
        }
        with patch.dict(os.environ, env, clear=False):
            config = LLMConfig.from_env()
            assert config.api_key == "my-key"
            assert config.base_url == "https://custom.api.com/v1"
            assert config.model == "custom-model"
            assert config.max_tokens == 512
            assert config.temperature == 0.9

    def test_validate_raises_on_empty_key(self):
        config = LLMConfig(api_key="")
        with pytest.raises(ValueError, match="AIMISI_LLM_API_KEY"):
            config.validate()

    def test_validate_passes_with_key(self):
        config = LLMConfig(api_key="test-key")
        config.validate()


class TestBuildMessages:
    def test_system_prompt_prepended(self):
        messages = [{"role": "user", "content": "你好"}]
        result = LangChainLLMClient._build_messages(messages, system_prompt="你是爱弥斯")
        assert result[0].type == "system"
        assert result[0].content == "你是爱弥斯"
        assert result[1].type == "human"

    def test_role_mapping_player_to_human(self):
        messages = [{"role": "player", "content": "你好"}]
        result = LangChainLLMClient._build_messages(messages)
        assert result[0].type == "human"
        assert result[0].content == "你好"

    def test_role_mapping_npc_to_ai(self):
        messages = [{"role": "npc", "content": "嗯~"}]
        result = LangChainLLMClient._build_messages(messages)
        assert result[0].type == "ai"

    def test_role_mapping_user_to_human(self):
        messages = [{"role": "user", "content": "你好"}]
        result = LangChainLLMClient._build_messages(messages)
        assert result[0].type == "human"

    def test_role_mapping_assistant_to_ai(self):
        messages = [{"role": "assistant", "content": "嗯~"}]
        result = LangChainLLMClient._build_messages(messages)
        assert result[0].type == "ai"

    def test_conversation_history_order(self):
        messages = [
            {"role": "player", "content": "你好"},
            {"role": "npc", "content": "嗯~"},
            {"role": "player", "content": "聊聊家人"},
        ]
        result = LangChainLLMClient._build_messages(messages, system_prompt="系统提示")
        assert len(result) == 4
        assert result[0].type == "system"
        assert result[1].type == "human"
        assert result[2].type == "ai"
        assert result[3].type == "human"


class TestLangChainLLMClient:
    def test_init_raises_on_empty_key(self):
        config = LLMConfig(api_key="")
        with pytest.raises(ValueError):
            LangChainLLMClient(config=config)

    def test_generate_calls_invoke(self):
        config = LLMConfig(api_key="test-key")
        client = LangChainLLMClient(config=config)
        mock_response = MagicMock()
        mock_response.content = "嗯~我在呢。"
        client._chat = MagicMock()
        client._chat.invoke.return_value = mock_response

        result = client.generate(
            messages=[{"role": "user", "content": "你好"}],
            system_prompt="你是爱弥斯",
        )
        assert result == "嗯~我在呢。"
        client._chat.invoke.assert_called_once()

    def test_generate_raises_on_empty_response(self):
        config = LLMConfig(api_key="test-key")
        client = LangChainLLMClient(config=config)
        mock_response = MagicMock()
        mock_response.content = ""
        client._chat = MagicMock()
        client._chat.invoke.return_value = mock_response

        with pytest.raises(RuntimeError, match="空回复"):
            client.generate(messages=[{"role": "user", "content": "你好"}])

    def test_generate_passes_overrides(self):
        config = LLMConfig(api_key="test-key")
        client = LangChainLLMClient(config=config)
        mock_response = MagicMock()
        mock_response.content = "回复"
        client._chat = MagicMock()
        client._chat.invoke.return_value = mock_response

        client.generate(
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=512,
            temperature=0.5,
        )
        call_kwargs = client._chat.invoke.call_args
        assert call_kwargs[1]["max_tokens"] == 512
        assert call_kwargs[1]["temperature"] == 0.5
