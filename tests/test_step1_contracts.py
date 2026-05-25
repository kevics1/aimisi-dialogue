import yaml

from src.core.dialogue_engine import DialogueEngine
from src.models.character import Character
from src.paths import CHARACTER_CONFIG_PATH, PROMPT_TEMPLATE_PATH


def test_character_can_be_loaded_from_yaml():
    with open(CHARACTER_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    character = Character(**raw_config)
    assert character.character_id == "aimisi"
    assert "提及家人" in character.emotion_triggers
    assert character.emotion_triggers["提及家人"].pleasure_delta > 0


def test_dialogue_engine_returns_structured_payload_with_memory_list(fake_vector_db, fake_llm_client):
    engine = DialogueEngine(
        character_config_path=str(CHARACTER_CONFIG_PATH),
        prompt_template_path=str(PROMPT_TEMPLATE_PATH),
        vector_db=fake_vector_db,
        llm_client=fake_llm_client,
    )

    result = engine.generate_dialogue("能讲讲你的家人吗？")

    assert result["npc_response"]
    assert isinstance(result["emotion_state"], dict)
    assert isinstance(result["retrieved_memories"], list)
    assert result["retrieved_memories"]
    assert "content" in result["retrieved_memories"][0]
    assert len(engine.conversation_history) == 2


def test_voice_lines_loaded_from_yaml():
    with open(CHARACTER_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    character = Character(**raw_config)
    assert character.voice_lines, "voice_lines 应该非空"
    assert "self_introduction" in character.voice_lines
    assert "inner_thoughts" in character.voice_lines
    assert "about_others" in character.voice_lines
    assert "leisure" in character.voice_lines

    # 检查 self_introduction 有 text 字段
    intro = character.voice_lines["self_introduction"]
    assert isinstance(intro, dict)
    assert "text" in intro
    assert "爱弥斯" in intro["text"]


def test_voice_mappings_expanded():
    with open(CHARACTER_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    character = Character(**raw_config)
    assert len(character.voice_mappings) >= 10, "voice_mappings 应至少有10个映射"
    assert "greeting" in character.voice_mappings
    assert "self_introduction" in character.voice_mappings
    assert "sad" in character.voice_mappings
    assert "determined" in character.voice_mappings


def test_select_voice_context_by_keyword(fake_vector_db, fake_llm_client):
    engine = DialogueEngine(
        character_config_path=str(CHARACTER_CONFIG_PATH),
        prompt_template_path=str(PROMPT_TEMPLATE_PATH),
        vector_db=fake_vector_db,
        llm_client=fake_llm_client,
    )

    # 提及"椿"应该选中 about_others.camphor
    voice_ctx = engine._select_voice_context("椿姐姐最近怎么样？")
    assert len(voice_ctx) > 0
    # 应包含关于椿的语音文本
    has_camphor = any("椿" in line for line in voice_ctx)
    assert has_camphor, "提及椿时应选中 about_others.camphor 语音"


def test_select_voice_context_by_emotion(fake_vector_db, fake_llm_client):
    engine = DialogueEngine(
        character_config_path=str(CHARACTER_CONFIG_PATH),
        prompt_template_path=str(PROMPT_TEMPLATE_PATH),
        vector_db=fake_vector_db,
        llm_client=fake_llm_client,
    )

    # 初始情感为中性，应返回 leisure 类别的语音
    voice_ctx = engine._select_voice_context("你好呀")
    assert len(voice_ctx) > 0, "中性情感下应返回语音参考"


def test_collect_voice_texts_nested_path():
    voice_lines = {
        "about_others": {
            "camphor": {"text": "椿姐姐和我一起...", "voice": "关于椿.wav"},
        }
    }
    result = DialogueEngine._collect_voice_texts(voice_lines, "about_others.camphor")
    assert result == ["椿姐姐和我一起..."]


def test_collect_voice_texts_list():
    voice_lines = {
        "leisure": [
            {"text": "试试看？", "voice": "闲趣1.wav"},
            {"text": "看这里~", "voice": "闲趣2.wav"},
        ]
    }
    result = DialogueEngine._collect_voice_texts(voice_lines, "leisure")
    assert result == ["试试看？", "看这里~"]
