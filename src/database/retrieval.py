"""混合检索评分逻辑：向量+关键词+属性+文件名+重要性。"""

from __future__ import annotations

import os
import re

# 默认评分权重
DEFAULT_WEIGHTS = {
    "vector": 0.60,
    "keyword": 0.20,
    "attribute": 0.15,
    "filename": 0.03,
    "importance": 0.02,
}


def tokenize(text: str) -> list[str]:
    """中文分词：优先 jieba，回退正则。"""
    try:
        import jieba
        return [w for w in jieba.cut(text) if w.strip()]
    except ImportError:
        return [w for w in re.findall(r"[一-鿿]+|[a-zA-Z0-9]+", text) if w.strip()]


def hybrid_score(
    vector_sim: float,
    keyword_overlap: float,
    attribute_boost: float,
    filename_score: float,
    importance: float,
    weights: dict[str, float] | None = None,
) -> float:
    """计算混合检索评分。

    score = w_v*vector + w_k*keyword + w_a*attribute + w_f*filename + w_i*importance
    """
    w = weights or DEFAULT_WEIGHTS
    return (
        w["vector"] * vector_sim
        + w["keyword"] * keyword_overlap
        + w["attribute"] * attribute_boost
        + w["filename"] * filename_score
        + w["importance"] * importance
    )


def compute_keyword_overlap(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """计算查询与文档的关键词重叠率。"""
    if not query_tokens or not doc_tokens:
        return 0.0
    overlap = sum(1 for t in query_tokens if t in doc_tokens)
    return overlap / len(query_tokens)


def compute_filename_score(query: str, source_key: str) -> float:
    """计算查询 token 与文件名 token 的重叠率。"""
    if not source_key:
        return 0.0
    query_tokens = set(tokenize(query))
    filename_tokens = set(tokenize(source_key))
    # 同时添加数字后缀剥离后的 token
    base = re.sub(r"\d+$", "", source_key)
    if base:
        filename_tokens.update(tokenize(base))
    if not query_tokens or not filename_tokens:
        return 0.0
    overlap = len(query_tokens & filename_tokens)
    return overlap / len(query_tokens)
