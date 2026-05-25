"""SSE 流式端点测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.api.app import create_app


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    app = create_app()
    with TestClient(app) as c:
        yield c


class TestStreamingEndpoint:
    def test_stream_endpoint_returns_501_for_stub_client(self, client):
        """LocalLLMClient 不支持 stream，应返回 501。"""
        # conftest autouse fixture 已清除 API Key，确保使用 stub
        response = client.post(
            "/dialogue/generate/stream",
            json={"player_input": "你好", "player_id": "p1", "session_id": "s1"},
        )
        assert response.status_code == 501

    def test_non_streaming_endpoint_still_works(self, client):
        """非流式端点在 stub 模式下正常返回。"""
        response = client.post(
            "/dialogue/generate",
            json={"player_input": "你好", "player_id": "p1", "session_id": "s1"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "npc_response" in data
        assert "emotion_state" in data
        assert "retrieved_memories" in data
