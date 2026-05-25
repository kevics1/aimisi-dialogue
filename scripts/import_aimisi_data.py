from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.attr_extractor import extract_attributes
from src.database.chunking import semantic_chunk, fixed_chunk
from src.paths import PROJECT_ROOT, SOURCE_JSON_PATH, VOICE_DIR


TOPIC_KEYWORDS: dict[str, list[str]] = {
    "家人": ["家人", "父母", "小屋", "纸飞机", "【TA】"],
    "游戏": ["游戏", "卡佳", "通关", "联机", "积分"],
    "学院": ["学院", "学部", "食堂", "同学", "教授"],
    "朋友": ["好友", "朋友", "埃拉拉", "诺娃", "塞莱斯特", "琳"],
    "隧者": ["隧者", "共鸣", "电子幽灵", "兵装"],
    "音乐": ["音乐", "歌友会", "曲子", "飞行雪绒", "网站"],
    "战斗": ["共鸣技能", "共鸣解放", "普攻", "重击", "冲刺"],
}

VOICE_CATEGORY_MAP: dict[str, str] = {
    # --- personality_voice ---
    "自我介绍": "self_introduction",
    "初奏": "first_encounter",
    "心声1": "inner_thoughts",
    "心声2": "inner_thoughts",
    "心声3": "inner_thoughts",
    "心声4": "inner_thoughts",
    "心声5": "inner_thoughts",
    "凝音1": "condensed_voice",
    "凝音2": "condensed_voice",
    "爱弥斯的喜好": "preferences.likes",
    "爱弥斯的烦恼": "preferences.worries",
    "喜欢的食物": "preferences.favorite_food",
    "讨厌的食物": "preferences.hated_food",
    "抱负和理想": "preferences.aspiration",
    "关于莫宁": "about_others.morning",
    "关于陆·赫斯": "about_others.lu_hess",
    "关于守岸人": "about_others.shorekeeper",
    "关于椿": "about_others.camphor",
    "关于隧者": "about_others.tunneler",
    "生日祝福": "birthday",
    "闲趣1": "leisure",
    "闲趣2": "leisure",
    "闲趣3": "leisure",
    "入队1": "join_team",
    "入队2": "join_team",
    "入队3": "join_team",
    "突破1": "breakthrough",
    "突破2": "breakthrough",
    "突破3": "breakthrough",
    "突破4": "breakthrough",
    "突破5": "breakthrough",
    # --- battle_voice (数字后缀文件用正则剥离后匹配) ---
    "共鸣技能": "battle.resonance_skill",
    "共鸣解放": "battle.resonance_burst",
    "普攻": "battle.normal_attack",
    "重击": "battle.heavy_attack",
    "空中重击": "battle.air_heavy_attack",
    "冲刺": "battle.dash",
    "力竭": "battle.exhaustion",
    "重伤": "battle.severe_hit",
    "受击": "battle.hit",
    "变奏技能": "battle.variation_skill",
    "感知": "battle.perception",
    "滑翔": "battle.glide",
    "获得补给": "battle.supply",
    "进战提醒": "battle.combat_alert",
    "声骸异能变身": "battle.echo_transform",
    "声骸异能召唤": "battle.echo_summon",
}


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\u3000", " ").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _extract_topics(text: str) -> list[str]:
    topics: list[str] = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            topics.append(topic)
    return topics


def _lookup_voice_category(filename: str) -> str:
    """\u67e5\u627e\u8bed\u97f3\u7c7b\u522b\uff1a\u5148\u7cbe\u786e\u5339\u914d\uff0c\u518d\u5265\u79bb\u6570\u5b57\u540e\u7f00\u5339\u914d\u3002"""
    category = VOICE_CATEGORY_MAP.get(filename, "")
    if category:
        return category
    base_name = re.sub(r"\d+$", "", filename)
    return VOICE_CATEGORY_MAP.get(base_name, "")


def chunk_text(text: str, strategy: str = "semantic") -> list[str]:
    """分块文本。strategy: 'semantic'（语义分块）或 'fixed_short'（固定短窗口）。"""
    text = _normalize_text(text)
    if strategy == "fixed_short":
        return fixed_chunk(text, max_length=150, overlap=20)
    return semantic_chunk(text, max_length=300, min_length=80, overlap_sentences=1)


def _memory_id(memory_type: str, source_key: str, chunk_index: int) -> str:
    digest = hashlib.md5(f"{memory_type}:{source_key}:{chunk_index}".encode("utf-8")).hexdigest()[:10]
    return f"{memory_type}_{digest}_{chunk_index}"


def _build_memory(memory_type: str, source: str, source_key: str, text: str, base_score: float, voice_category: str = "", chunk_strategy: str = "semantic") -> list[dict[str, Any]]:
    chunks = chunk_text(text, strategy=chunk_strategy)
    memories: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        if not chunk:
            continue
        topics = _extract_topics(chunk)
        metadata: dict[str, Any] = {
            "character_id": "aimisi",
            "memory_type": memory_type,
            "source": source,
            "importance_score": base_score,
            "source_key": source_key,
            "is_chunk": len(chunks) > 1,
            "chunk_index": idx,
        }
        if voice_category:
            metadata["voice_category"] = voice_category
        # Only add topic if non-empty (ChromaDB requires non-empty lists)
        if topics:
            metadata["topic"] = topics
        memories.append(
            {
                "id": _memory_id(memory_type, source_key, idx),
                "text": chunk,
                "metadata": metadata,
            }
        )
    return memories


def _load_json_source(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _extract_from_json(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    basic = raw.get("character_basic", {})
    if basic:
        basic_text = "；".join(f"{k}:{v}" for k, v in basic.items())
        out.extend(_build_memory("character_profile", "character_basic", "character_basic", basic_text, 0.9))

    profile = raw.get("character_profile", {})
    if isinstance(profile, dict):
        for key, value in profile.items():
            out.extend(_build_memory("character_story", "character_profile", str(key), str(value), 0.95))

    precious = raw.get("precious_items", {})
    if isinstance(precious, dict):
        for key, value in precious.items():
            out.extend(_build_memory("precious_item", "precious_items", str(key), str(value), 0.9))

    return out


def _extract_from_voice_dir(root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    personality_dir = root / "personality_voice"
    if not personality_dir.exists():
        return out

    for path in sorted(personality_dir.glob("*.txt")):
        text = path.stem + "：" + _normalize_text(path.read_text(encoding="utf-8"))
        category = _lookup_voice_category(path.stem)
        out.extend(_build_memory("personality_voice", "personality_voice", path.stem, text, 0.8, voice_category=category))

    return out


def _extract_from_battle_dir(root: Path) -> list[dict[str, Any]]:
    """扫描 battle_voice/ 目录，提取战斗语音记忆。"""
    out: list[dict[str, Any]] = []
    battle_dir = root / "battle_voice"
    if not battle_dir.exists():
        return out

    for path in sorted(battle_dir.glob("*.txt")):
        text = path.stem + "：" + _normalize_text(path.read_text(encoding="utf-8"))
        category = _lookup_voice_category(path.stem)
        out.extend(_build_memory("battle_voice", "battle_voice", path.stem, text, 0.6, voice_category=category, chunk_strategy="fixed_short"))

    return out


def _extract_from_other_dir(root: Path) -> list[dict[str, Any]]:
    """扫描 other_voice/ 目录，提取心声、突破、闲趣记忆。"""
    out: list[dict[str, Any]] = []
    other_dir = root / "other_voice"
    if not other_dir.exists():
        return out

    for path in sorted(other_dir.glob("*.txt")):
        text = path.stem + "：" + _normalize_text(path.read_text(encoding="utf-8"))
        category = _lookup_voice_category(path.stem)
        out.extend(_build_memory("other_voice", "other_voice", path.stem, text, 0.7, voice_category=category))

    return out


def extract_aimisi_memories() -> list[dict[str, Any]]:
    if not SOURCE_JSON_PATH.exists():
        raise FileNotFoundError(f"未找到角色源文件: {SOURCE_JSON_PATH}")
    if not VOICE_DIR.exists():
        raise FileNotFoundError(f"未找到语音目录: {VOICE_DIR}")

    raw_json = _load_json_source(SOURCE_JSON_PATH)
    memories = (
        _extract_from_json(raw_json)
        + _extract_from_voice_dir(VOICE_DIR)
        + _extract_from_battle_dir(VOICE_DIR)
        + _extract_from_other_dir(VOICE_DIR)
    )

    dedup: dict[str, dict[str, Any]] = {}
    for item in memories:
        dedup[item["id"]] = item
    return list(dedup.values())


def main() -> None:
    memories = extract_aimisi_memories()
    output_dir = PROJECT_ROOT / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "aimisi_memories.json"
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(memories, fp, ensure_ascii=False, indent=2)
    print(f"导出完成: {output_path}")
    print(f"记忆条数: {len(memories)}")


if __name__ == "__main__":
    main()

