from fastapi.testclient import TestClient

from src.api.app import create_app


def test_generate_dialogue_api_returns_expected_schema():
    client = TestClient(create_app())
    payload = {
        "player_input": "能讲讲你的家人吗？",
        "player_id": "player_123",
        "session_id": "session_456",
    }

    response = client.post("/dialogue/generate", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert isinstance(body.get("npc_response"), str) and body["npc_response"]
    assert isinstance(body.get("emotion_state"), dict)
    assert {"pleasure", "arousal", "dominance"} <= set(body["emotion_state"].keys())
    assert isinstance(body.get("retrieved_memories"), list)


def test_generate_dialogue_api_rejects_blank_input():
    client = TestClient(create_app())
    payload = {
        "player_input": "",
        "player_id": "player_123",
        "session_id": "session_456",
    }

    response = client.post("/dialogue/generate", json=payload)
    assert response.status_code == 422

