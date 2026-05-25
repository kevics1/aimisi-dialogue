"""属性提取和增强检索测试。"""

from src.database.attr_extractor import extract_attributes, compute_attribute_boost
from src.database.retrieval import (
    hybrid_score,
    compute_keyword_overlap,
    compute_filename_score,
    tokenize,
)


class TestExtractAttributes:
    def test_battle_voice(self):
        attrs = extract_attributes("共鸣技能1", "battle.resonance_skill")
        assert "battle.resonance_skill" in attrs
        assert "battle" in attrs

    def test_personality_voice(self):
        attrs = extract_attributes("关于莫宁", "about_others.morning")
        assert "about_others.morning" in attrs
        assert "about_others" in attrs

    def test_preference(self):
        attrs = extract_attributes("爱弥斯的喜好", "preferences.likes")
        assert "preference" in attrs

    def test_no_category(self):
        attrs = extract_attributes("自我介绍", "")
        assert "self_introduction" in attrs

    def test_unknown_file(self):
        attrs = extract_attributes("未知文件", "")
        assert attrs == []


class TestAttributeBoost:
    def test_match_battle(self):
        meta = {"attributes": ["battle.resonance_skill", "battle"]}
        assert compute_attribute_boost("战斗时说什么？", meta) == 1.0

    def test_match_preference(self):
        meta = {"attributes": ["preference", "preferences.likes"]}
        assert compute_attribute_boost("爱弥斯有什么爱好？", meta) == 1.0

    def test_no_match(self):
        meta = {"attributes": ["battle"]}
        assert compute_attribute_boost("爱弥斯的烦恼", meta) == 0.0

    def test_no_attributes(self):
        meta = {}
        assert compute_attribute_boost("战斗", meta) == 0.0


class TestHybridScore:
    def test_weights_sum_to_one(self):
        from src.database.retrieval import DEFAULT_WEIGHTS
        total = sum(DEFAULT_WEIGHTS.values())
        assert abs(total - 1.0) < 0.01

    def test_pure_vector(self):
        score = hybrid_score(1.0, 0.0, 0.0, 0.0, 0.0)
        assert abs(score - 0.60) < 0.01

    def test_all_components(self):
        score = hybrid_score(0.8, 0.5, 1.0, 0.3, 0.7)
        assert 0.0 < score < 1.5


class TestKeywordOverlap:
    def test_full_overlap(self):
        tokens_q = tokenize("爱弥斯的爱好")
        tokens_d = tokenize("爱弥斯的爱好")
        assert compute_keyword_overlap(tokens_q, tokens_d) == 1.0

    def test_no_overlap(self):
        tokens_q = tokenize("战斗")
        tokens_d = tokenize("食物")
        assert compute_keyword_overlap(tokens_q, tokens_d) == 0.0


class TestFilenameScore:
    def test_exact_match(self):
        score = compute_filename_score("共鸣技能", "共鸣技能1")
        assert score > 0.0

    def test_no_match(self):
        score = compute_filename_score("食物", "共鸣技能1")
        assert score == 0.0
