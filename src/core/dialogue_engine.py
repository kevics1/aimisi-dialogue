from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, TemplateNotFound

from src.models.character import Character, EmotionTrigger
from src.models.memory import RetrievedMemory

# 情感标签到语音类别的映射
_EMOTION_VOICE_MAP: dict[str, list[str]] = {
    "兴奋": ["leisure", "join_team", "inner_thoughts"],
    "愉快": ["leisure", "self_introduction", "preferences"],
    "平静": ["condensed_voice", "about_others", "inner_thoughts"],
    "愤怒": ["condensed_voice", "join_team", "inner_thoughts"],
    "悲伤": ["inner_thoughts", "condensed_voice", "about_others"],
    "中性": ["leisure", "preferences", "about_others"],
}

# 关键词到语音类别的映射
_KEYWORD_VOICE_MAP: dict[str, list[str]] = {
    "莫宁": ["about_others.morning"],
    "陆": ["about_others.lu_hess"],
    "赫斯": ["about_others.lu_hess"],
    "守岸人": ["about_others.shorekeeper"],
    "椿": ["about_others.camphor"],
    "隧者": ["about_others.tunneler"],
    "生日": ["birthday"],
    "喜好": ["preferences.likes"],
    "烦恼": ["preferences.worries"],
    "食物": ["preferences.favorite_food", "preferences.hated_food"],
    "理想": ["preferences.aspiration"],
    "抱负": ["preferences.aspiration"],
    "入队": ["join_team"],
    "突破": ["breakthrough"],
}


class DialogueEngine:
    def __init__(
        self,
        character_config_path: str,
        prompt_template_path: str,
        vector_db: Any,
        llm_client: Any,
    ) -> None:
        self.character_config_path = Path(character_config_path)
        self.prompt_template_path = Path(prompt_template_path)
        self.vector_db = vector_db
        self.llm_client = llm_client

        if not self.character_config_path.exists():
            raise FileNotFoundError(f"角色配置文件不存在: {self.character_config_path}")
        if not self.prompt_template_path.exists():
            raise FileNotFoundError(f"Prompt 模板不存在: {self.prompt_template_path}")
        if not hasattr(self.vector_db, "hybrid_retrieve"):
            raise TypeError("vector_db 必须实现 hybrid_retrieve(query, top_k, character_id)")
        if not hasattr(self.llm_client, "generate"):
            raise TypeError("llm_client 必须实现 generate(messages, system_prompt, ...)")

        self.character = self._load_character(self.character_config_path)
        self.current_emotion = self.character.current_emotion.model_copy(deep=True)
        self.conversation_history: list[dict[str, str]] = []

        # 多会话支持：每个 session 独立维护历史和情感
        self._session_histories: dict[str, list[dict[str, str]]] = {}
        self._session_emotions: dict[str, EmotionState] = {}
        self._max_history_turns = 20  # 每个会话最多保留 20 轮（40 条消息）

        self.prompt_env = Environment(
            loader=FileSystemLoader(str(self.prompt_template_path.parent)),
            autoescape=False,
        )
        try:
            self.prompt_template = self.prompt_env.get_template(self.prompt_template_path.name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(f"无法加载 Prompt 模板: {self.prompt_template_path}") from exc

    def _load_character(self, config_path: Path) -> Character:
        with config_path.open("r", encoding="utf-8") as fp:
            raw = yaml.safe_load(fp)
        return Character(**raw)

    def _get_emotion(self, session_id: str) -> EmotionState:
        if session_id not in self._session_emotions:
            self._session_emotions[session_id] = self.character.current_emotion.model_copy(deep=True)
        return self._session_emotions[session_id]

    def _get_history(self, session_id: str) -> list[dict[str, str]]:
        if session_id not in self._session_histories:
            self._session_histories[session_id] = []
        return self._session_histories[session_id]

    def _append_history(self, session_id: str, role: str, content: str) -> None:
        history = self._get_history(session_id)
        history.append({"role": role, "content": content})
        # 保留最近 _max_history_turns 轮（每轮 2 条消息）
        max_messages = self._max_history_turns * 2
        if len(history) > max_messages:
            self._session_histories[session_id] = history[-max_messages:]

    def _detect_trigger(self, player_input: str) -> list[EmotionTrigger]:
        matched: list[EmotionTrigger] = []
        for trigger in self.character.emotion_triggers.values():
            if any(keyword in player_input for keyword in trigger.keywords):
                matched.append(trigger)
        return matched

    def _update_emotion(self, player_input: str) -> None:
        for trigger in self._detect_trigger(player_input):
            self.current_emotion.apply_delta(
                pleasure=trigger.pleasure_delta,
                arousal=trigger.arousal_delta,
                dominance=trigger.dominance_delta,
            )

    def retrieve_memories(self, query: str, top_k: int = 3) -> list[RetrievedMemory]:
        raw_memories = self.vector_db.hybrid_retrieve(
            query,
            top_k=top_k,
            character_id=self.character.character_id,
        )

        normalized: list[RetrievedMemory] = []
        for item in raw_memories:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            normalized.append(
                RetrievedMemory(
                    content=text,
                    score=float(item.get("score", 0.0)),
                    metadata=dict(item.get("metadata", {})),
                )
            )
        return normalized

    def _select_voice_context(self, player_input: str) -> list[str]:
        """根据情感状态和玩家输入选择相关的语音文本，供提示词参考。"""
        voice_lines = self.character.voice_lines
        if not voice_lines:
            return []

        selected: list[str] = []

        # 1. 根据关键词匹配语音类别
        for keyword, categories in _KEYWORD_VOICE_MAP.items():
            if keyword in player_input:
                for cat in categories:
                    texts = self._collect_voice_texts(voice_lines, cat)
                    selected.extend(texts)

        # 2. 根据情感状态补充语音类别
        emotion_label = self.current_emotion.label()
        emotion_categories = _EMOTION_VOICE_MAP.get(emotion_label, ["leisure"])
        for cat in emotion_categories:
            texts = self._collect_voice_texts(voice_lines, cat)
            selected.extend(texts)

        # 去重并限制数量
        seen: set[str] = set()
        unique: list[str] = []
        for text in selected:
            if text not in seen:
                seen.add(text)
                unique.append(text)
            if len(unique) >= 5:
                break
        return unique

    @staticmethod
    def _collect_voice_texts(voice_lines: dict[str, Any], category_path: str) -> list[str]:
        """从 voice_lines 中按类别路径收集语音文本。

        category_path 支持点号分隔的嵌套路径，如 'about_others.morning'。
        """
        parts = category_path.split(".")
        node: Any = voice_lines
        for part in parts:
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return []

        if isinstance(node, dict):
            if "text" in node:
                return [node["text"]]
            # 嵌套字典（如 preferences），收集所有子项的 text
            texts: list[str] = []
            for value in node.values():
                if isinstance(value, dict) and "text" in value:
                    texts.append(value["text"])
            return texts
        if isinstance(node, list):
            return [entry["text"] for entry in node if isinstance(entry, dict) and "text" in entry]
        return []

    def _render_system_prompt(self, player_input: str, retrieved_memories: list[RetrievedMemory], voice_context: list[str] | None = None) -> str:
        memory_summary = (
            self.character.memory_summary
            if self.conversation_history
            else "这是第一次对话。"
        )
        return self.prompt_template.render(
            character=self.character,
            emotion=self.current_emotion,
            emotion_label=self.current_emotion.label(),
            affinity_score=75,
            memory_summary=memory_summary,
            retrieved_memories=[memory.model_dump() for memory in retrieved_memories],
            voice_context=voice_context or [],
            player_input=player_input,
        )

    def generate_dialogue(self, player_input: str) -> dict[str, Any]:
        if not player_input or not player_input.strip():
            raise ValueError("player_input 不能为空")
        retrieved_memories = self.retrieve_memories(player_input, top_k=3)
        voice_context = self._select_voice_context(player_input)
        system_prompt = self._render_system_prompt(player_input, retrieved_memories, voice_context=voice_context)
        messages = list(self.conversation_history) + [{"role": "player", "content": player_input}]
        npc_response = self.llm_client.generate(
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=256,
            temperature=0.7,
        )
        if not str(npc_response).strip():
            raise RuntimeError("LLM 返回了空回复")

        self._update_emotion(player_input)
        self.conversation_history.append({"role": "player", "content": player_input})
        self.conversation_history.append({"role": "npc", "content": str(npc_response)})

        return {
            "npc_response": str(npc_response),
            "emotion_state": self.current_emotion.model_dump(),
            "retrieved_memories": [memory.model_dump() for memory in retrieved_memories],
        }

    def generate_dialogue_stream(self, player_input: str) -> Generator[str, None, None]:
        """流式生成对话，逐 token yield 回复文本。"""
        if not player_input or not player_input.strip():
            raise ValueError("player_input 不能为空")
        if not hasattr(self.llm_client, "stream"):
            raise TypeError("llm_client 必须实现 stream() 方法以支持流式响应")

        retrieved_memories = self.retrieve_memories(player_input, top_k=3)
        voice_context = self._select_voice_context(player_input)
        system_prompt = self._render_system_prompt(player_input, retrieved_memories, voice_context=voice_context)
        messages = list(self.conversation_history) + [{"role": "player", "content": player_input}]

        full_parts: list[str] = []
        for token in self.llm_client.stream(
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=256,
            temperature=0.7,
        ):
            full_parts.append(token)
            yield token

        full_response = "".join(full_parts)
        if not full_response.strip():
            raise RuntimeError("LLM 返回了空回复")

        self._update_emotion(player_input)
        self.conversation_history.append({"role": "player", "content": player_input})
        self.conversation_history.append({"role": "npc", "content": full_response})

