"""项目路径常量，集中定义所有文件系统路径。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

CHARACTER_CONFIG_PATH = CONFIG_DIR / "characters" / "aimisi.yaml"
PROMPT_TEMPLATE_PATH = CONFIG_DIR / "prompts" / "aimisi_system_prompt.j2"

RAW_DATA_DIR = DATA_DIR / "raw" / "aimisi"
SOURCE_JSON_PATH = RAW_DATA_DIR / "aimisi.json"
VOICE_DIR = RAW_DATA_DIR

VECTOR_DB_DIR = DATA_DIR / "chroma_db"
CONVERSATIONS_DIR = DATA_DIR / "conversations"

MODELS_DIR = PROJECT_ROOT / "models"
EMBEDDING_MODEL_DIR = MODELS_DIR / "bge-small-zh-v1.5"