from __future__ import annotations

import json
import os
import warnings

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.core.dialogue_engine import DialogueEngine
from src.database.collections import MultiCollectionStore
from src.llm.stub import LocalLLMClient
from src.paths import CHARACTER_CONFIG_PATH, PROMPT_TEMPLATE_PATH, VECTOR_DB_DIR


def _build_llm_client():
    """根据环境变量选择 LLM 客户端。"""
    api_key = os.getenv("AIMISI_LLM_API_KEY", "")
    _PLACEHOLDER_KEYS = {"", "your_api_key_here", "sk-your-openai-api-key-here"}
    if api_key and api_key not in _PLACEHOLDER_KEYS:
        from src.llm import LangChainLLMClient, LLMConfig

        config = LLMConfig.from_env()
        return LangChainLLMClient(config=config)
    warnings.warn(
        "AIMISI_LLM_API_KEY 未设置，使用 stub LLM 客户端。"
        "请设置环境变量以启用真实 LLM。",
        stacklevel=2,
    )
    return LocalLLMClient()


def build_default_engine() -> DialogueEngine:
    vector_db = MultiCollectionStore(persist_directory=VECTOR_DB_DIR)
    llm_client = _build_llm_client()
    return DialogueEngine(
        character_config_path=str(CHARACTER_CONFIG_PATH),
        prompt_template_path=str(PROMPT_TEMPLATE_PATH),
        vector_db=vector_db,
        llm_client=llm_client,
    )


router = APIRouter(prefix="/dialogue", tags=["dialogue"])
_ENGINE: DialogueEngine | None = None


def get_engine() -> DialogueEngine:
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    _ENGINE = build_default_engine()
    return _ENGINE


class DialogueRequest(BaseModel):
    player_input: str = Field(min_length=1)
    player_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


class DialogueResponse(BaseModel):
    npc_response: str
    emotion_state: dict
    retrieved_memories: list[dict]


@router.post("/generate", response_model=DialogueResponse)
def generate_dialogue(request: DialogueRequest) -> DialogueResponse:
    try:
        engine = get_engine()
        result = engine.generate_dialogue(request.player_input)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, TypeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return DialogueResponse(
        npc_response=result["npc_response"],
        emotion_state=result["emotion_state"],
        retrieved_memories=result["retrieved_memories"],
    )


@router.post("/generate/stream")
async def generate_dialogue_stream(request: DialogueRequest):
    """SSE 流式对话端点。逐 token 返回生成内容。"""
    from sse_starlette.sse import EventSourceResponse

    engine = get_engine()

    if not hasattr(engine.llm_client, "stream"):
        raise HTTPException(
            status_code=501,
            detail="当前 LLM 客户端不支持流式响应",
        )

    def event_generator():
        # 预检索：发送元数据（情感状态 + 检索到的记忆）
        retrieved_memories = engine.retrieve_memories(request.player_input, top_k=3)
        metadata = {
            "type": "metadata",
            "emotion_state": engine.current_emotion.model_dump(),
            "retrieved_memories": [m.model_dump() for m in retrieved_memories],
        }
        yield {"data": json.dumps(metadata, ensure_ascii=False)}

        # 流式生成 token
        full_parts: list[str] = []
        for token in engine.generate_dialogue_stream(request.player_input):
            full_parts.append(token)
            yield {"data": json.dumps({"type": "token", "content": token}, ensure_ascii=False)}

        # 完成事件
        full_response = "".join(full_parts)
        yield {"data": json.dumps({"type": "done", "npc_response": full_response}, ensure_ascii=False)}

    return EventSourceResponse(event_generator())