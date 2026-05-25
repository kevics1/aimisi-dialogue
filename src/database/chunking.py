"""语义分块策略：尊重段落/句子边界，避免句中截断。"""

from __future__ import annotations

import re

# 中文句子终止符
_SENTENCE_END_RE = re.compile(r"[。！？…]+")
# 段落分隔
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")


def _split_sentences(text: str) -> list[str]:
    """按中文句号/感叹号/问号/省略号切分句子。"""
    parts = _SENTENCE_END_RE.split(text)
    ends = _SENTENCE_END_RE.findall(text)
    sentences: list[str] = []
    for i, part in enumerate(parts):
        s = part.strip()
        if not s:
            continue
        if i < len(ends):
            s += ends[i]
        sentences.append(s)
    return sentences


def semantic_chunk(
    text: str,
    max_length: int = 300,
    min_length: int = 80,
    overlap_sentences: int = 1,
) -> list[str]:
    """语义分块：先按段落切，超长段落按句子切，短块合并。

    Args:
        text: 待分块文本
        max_length: 块最大字符数
        min_length: 块最小字符数（低于此值与下一块合并）
        overlap_sentences: 块间重叠句子数
    """
    if len(text) <= max_length:
        return [text] if text.strip() else []

    # 第一步：按段落切分
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]

    # 第二步：超长段落按句子切分
    segments: list[str] = []
    for para in paragraphs:
        if len(para) <= max_length:
            segments.append(para)
        else:
            sentences = _split_sentences(para)
            buf = ""
            for sent in sentences:
                if buf and len(buf) + len(sent) > max_length:
                    segments.append(buf.strip())
                    buf = sent
                else:
                    buf += sent
            if buf.strip():
                segments.append(buf.strip())

    # 第三步：短块合并（< min_length 的与下一块合并）
    merged: list[str] = []
    i = 0
    while i < len(segments):
        current = segments[i]
        while i + 1 < len(segments) and len(current) < min_length:
            i += 1
            current = current + "\n" + segments[i]
        merged.append(current)
        i += 1

    # 第四步：添加重叠句子
    if overlap_sentences <= 0 or len(merged) <= 1:
        return merged

    result: list[str] = []
    for idx, chunk in enumerate(merged):
        if idx > 0 and overlap_sentences > 0:
            prev_sentences = _split_sentences(merged[idx - 1])
            overlap = "".join(prev_sentences[-overlap_sentences:])
            chunk = overlap + chunk
        result.append(chunk)

    return result


def fixed_chunk(
    text: str,
    max_length: int = 150,
    overlap: int = 20,
) -> list[str]:
    """固定窗口分块：适用于短文本（如战斗语音）。

    Args:
        text: 待分块文本
        max_length: 块最大字符数
        overlap: 块间重叠字符数
    """
    if len(text) <= max_length:
        return [text] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_length
        chunks.append(text[start:end])
        start = end - overlap

    return chunks
