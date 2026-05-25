"""文件名→属性提取：从语音文件名和类别中提取语义属性标签。"""

from __future__ import annotations

import re

# 文件名→属性提取规则
_FILENAME_ATTR_RULES: list[tuple[str, list[str]]] = [
    # 关于类：关于X → about_person+X
    (r"^关于(.+)$", ["about_person"]),
    # 爱弥斯的X → preference+X
    (r"^爱弥斯的(.+)$", ["preference"]),
    # 喜欢的X → preference.likes
    (r"^喜欢的(.+)$", ["preference.likes"]),
    # 讨厌的X → preference.hates
    (r"^讨厌的(.+)$", ["preference.hates"]),
    # 战斗类
    (r"^共鸣技能$", ["battle.resonance_skill"]),
    (r"^共鸣解放$", ["battle.resonance_burst"]),
    (r"^普攻$", ["battle.normal_attack"]),
    (r"^重击$", ["battle.heavy_attack"]),
    (r"^空中重击$", ["battle.air_heavy_attack"]),
    (r"^冲刺$", ["battle.dash"]),
    (r"^力竭$", ["battle.exhaustion"]),
    (r"^重伤$", ["battle.severe_hit"]),
    (r"^受击$", ["battle.hit"]),
    (r"^变奏技能$", ["battle.variation_skill"]),
    (r"^声骸异能变身$", ["battle.echo_transform"]),
    (r"^声骸异能召唤$", ["battle.echo_summon"]),
    # 日常类
    (r"^心声$", ["inner_thoughts"]),
    (r"^闲趣$", ["leisure"]),
    (r"^突破$", ["breakthrough"]),
    (r"^自我介绍$", ["self_introduction"]),
    (r"^初奏$", ["first_encounter"]),
    (r"^凝音$", ["condensed_voice"]),
    (r"^生日祝福$", ["birthday"]),
    (r"^入队$", ["join_team"]),
    (r"^感知$", ["battle.perception"]),
    (r"^滑翔$", ["battle.glide"]),
    (r"^获得补给$", ["battle.supply"]),
    (r"^进战提醒$", ["battle.combat_alert"]),
    # 抱负
    (r"^抱负和理想$", ["preference.aspiration"]),
]

# 查询关键词→属性类型映射（用于属性 Boost）
_QUERY_ATTR_BOOSTS: dict[str, list[str]] = {
    "爱好": ["preference", "preference.likes"],
    "喜欢": ["preference", "preference.likes"],
    "讨厌": ["preference", "preference.hates"],
    "烦恼": ["preference"],
    "理想": ["preference.aspiration"],
    "抱负": ["preference.aspiration"],
    "战斗": ["battle", "battle.resonance_skill", "battle.resonance_burst", "battle.normal_attack"],
    "技能": ["battle.resonance_skill", "battle.variation_skill"],
    "共鸣": ["battle.resonance_skill", "battle.resonance_burst"],
    "心声": ["inner_thoughts"],
    "突破": ["breakthrough"],
    "生日": ["birthday"],
    "初奏": ["first_encounter"],
    "闲趣": ["leisure"],
    "关于": ["about_person"],
    "莫宁": ["about_person"],
    "陆·赫斯": ["about_person"],
    "守岸人": ["about_person"],
    "椿": ["about_person"],
    "隧者": ["about_person"],
}


def extract_attributes(filename: str, voice_category: str = "") -> list[str]:
    """从文件名和语音类别中提取属性标签。

    Args:
        filename: 文件名（不含扩展名），如"共鸣技能1"、"关于莫宁"
        voice_category: 语音类别，如"battle.resonance_skill"、"about_others.morning"

    Returns:
        属性标签列表，如["battle.resonance_skill"]
    """
    attrs: list[str] = []

    # 从 voice_category 提取（最精确）
    if voice_category:
        # 取最后一段作为属性（如 about_others.morning → about_others.morning）
        attrs.append(voice_category)
        # 同时添加父级属性（如 about_others.morning → about_others）
        parts = voice_category.rsplit(".", 1)
        if len(parts) > 1:
            attrs.append(parts[0])

    # 从文件名提取（剥离数字后缀后匹配）
    base_name = re.sub(r"\d+$", "", filename)
    for pattern, attr_types in _FILENAME_ATTR_RULES:
        if re.match(pattern, base_name):
            attrs.extend(attr_types)
            break

    return list(dict.fromkeys(attrs))  # 去重保序


def compute_attribute_boost(query: str, metadata: dict) -> float:
    """计算查询与文档属性的匹配 Boost 分数。

    Args:
        query: 用户查询文本
        metadata: 文档元数据，需包含 "attributes" 字段

    Returns:
        1.0（匹配）或 0.0（不匹配）
    """
    doc_attrs = metadata.get("attributes", [])
    if not doc_attrs:
        return 0.0

    for keyword, boost_attrs in _QUERY_ATTR_BOOSTS.items():
        if keyword in query:
            if any(attr in doc_attrs for attr in boost_attrs):
                return 1.0

    return 0.0
