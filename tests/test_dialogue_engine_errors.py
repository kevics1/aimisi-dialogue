import pytest

from src.core.dialogue_engine import DialogueEngine
from src.paths import CHARACTER_CONFIG_PATH, PROMPT_TEMPLATE_PATH, PROJECT_ROOT


def test_generate_dialogue_rejects_blank_input(fake_empty_vector_db, fake_llm_client):
    engine = DialogueEngine(
        character_config_path=str(CHARACTER_CONFIG_PATH),
        prompt_template_path=str(PROMPT_TEMPLATE_PATH),
        vector_db=fake_empty_vector_db,
        llm_client=fake_llm_client,
    )

    with pytest.raises(ValueError, match="player_input"):
        engine.generate_dialogue("   ")


def test_dialogue_engine_raises_when_config_missing(fake_empty_vector_db, fake_llm_client):
    with pytest.raises(FileNotFoundError):
        DialogueEngine(
            character_config_path=str(PROJECT_ROOT / "config" / "characters" / "missing.yaml"),
            prompt_template_path=str(PROMPT_TEMPLATE_PATH),
            vector_db=fake_empty_vector_db,
            llm_client=fake_llm_client,
        )
