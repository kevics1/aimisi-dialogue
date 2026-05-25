"""共享测试夹具。"""

from __future__ import annotations

import os

import pytest


class FakeVectorDB:
    """返回与 DialogueEngine.retrieve_memories() 兼容的原始字典。"""

    def hybrid_retrieve(self, query, top_k=3, character_id=None):
        _ = (query, top_k, character_id)
        return [
            {
                "text": "测试记忆内容",
                "score": 0.9,
                "metadata": {
                    "character_id": character_id or "aimisi",
                    "memory_type": "test",
                    "topic": ["测试"],
                    "importance_score": 0.5,
                },
            }
        ]


class FakeEmptyVectorDB:
    """返回空结果，用于测试无记忆场景。"""

    def hybrid_retrieve(self, query, top_k=3, character_id=None):
        _ = (query, top_k, character_id)
        return []


class FakeLLMClient:
    def generate(self, messages, system_prompt=None, max_tokens=None, temperature=None):
        _ = (messages, system_prompt, max_tokens, temperature)
        return "测试回复"


@pytest.fixture(autouse=True)
def _isolate_llm_env():
    """自动 fixture：测试期间移除 LLM API Key，强制使用 stub 客户端；同时使用哈希嵌入加速启动。"""
    key = os.environ.pop("AIMISI_LLM_API_KEY", None)
    old_hash = os.environ.get("AIMISI_USE_HASH_EMBEDDING")
    os.environ["AIMISI_USE_HASH_EMBEDDING"] = "1"
    try:
        import src.api.routes.dialogue as dialogue_module
        dialogue_module._ENGINE = None
    except ImportError:
        pass
    yield
    if key is not None:
        os.environ["AIMISI_LLM_API_KEY"] = key
    if old_hash is None:
        os.environ.pop("AIMISI_USE_HASH_EMBEDDING", None)
    else:
        os.environ["AIMISI_USE_HASH_EMBEDDING"] = old_hash


@pytest.fixture
def fake_vector_db():
    return FakeVectorDB()


@pytest.fixture
def fake_empty_vector_db():
    return FakeEmptyVectorDB()


@pytest.fixture
def fake_llm_client():
    return FakeLLMClient()


@pytest.fixture
def character_config_path():
    from src.paths import CHARACTER_CONFIG_PATH
    return str(CHARACTER_CONFIG_PATH)


@pytest.fixture
def prompt_template_path():
    from src.paths import PROMPT_TEMPLATE_PATH
    return str(PROMPT_TEMPLATE_PATH)
