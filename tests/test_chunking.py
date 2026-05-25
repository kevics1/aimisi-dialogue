"""语义分块模块测试。"""

from src.database.chunking import semantic_chunk, fixed_chunk


class TestSemanticChunk:
    def test_short_text_single_chunk(self):
        result = semantic_chunk("这是一段短文本。")
        assert result == ["这是一段短文本。"]

    def test_empty_text(self):
        result = semantic_chunk("")
        assert result == []

    def test_paragraph_split(self):
        text = "第一段内容，这是一段比较长的文本，用来测试段落切分功能是否正常工作。\n\n第二段内容，这也是一段比较长的文本，用来测试段落切分功能是否正常工作。\n\n第三段内容，这同样是一段比较长的文本，用来测试段落切分功能是否正常工作。"
        result = semantic_chunk(text, max_length=50, min_length=5)
        assert len(result) == 3

    def test_sentence_split_long_paragraph(self):
        text = "这是第一句话。这是第二句话。这是第三句话。这是第四句话。这是第五句话。这是第六句话。这是第七句话。这是第八句话。"
        result = semantic_chunk(text, max_length=30, min_length=5)
        assert all(len(c) <= 60 for c in result)  # 允许重叠导致的略超
        assert len(result) > 1

    def test_min_length_merge(self):
        text = "短。\n\n这是足够长的一段文本，应该单独成块，因为它的长度超过了最小阈值。"
        result = semantic_chunk(text, max_length=300, min_length=80)
        # 短块应被合并
        assert len(result) == 1

    def test_overlap_sentences(self):
        text = "第一句话。第二句话。第三句话。\n\n第四句话。第五句话。第六句话。"
        result = semantic_chunk(text, max_length=20, min_length=5, overlap_sentences=1)
        # 第二块应包含第一块的最后一句话
        if len(result) >= 2:
            assert "第三句话" in result[1]

    def test_no_overlap_when_disabled(self):
        text = "第一句话。第二句话。\n\n第三句话。第四句话。"
        result = semantic_chunk(text, max_length=20, min_length=5, overlap_sentences=0)
        if len(result) >= 2:
            assert "第二句话" not in result[1]


class TestFixedChunk:
    def test_short_text(self):
        result = fixed_chunk("短文本")
        assert result == ["短文本"]

    def test_long_text(self):
        text = "a" * 500
        result = fixed_chunk(text, max_length=150, overlap=20)
        assert len(result) > 1
        assert all(len(c) <= 150 for c in result)

    def test_overlap(self):
        text = "a" * 300
        result = fixed_chunk(text, max_length=150, overlap=20)
        if len(result) >= 2:
            # 第二块开头应与第一块结尾重叠
            assert result[1][:20] == result[0][-20:]

    def test_empty_text(self):
        result = fixed_chunk("")
        assert result == []
