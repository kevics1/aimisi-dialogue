"""检索质量评估：MRR@k、Recall@k、NDCG@k 指标计算。"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.collections import MultiCollectionStore
from src.paths import VECTOR_DB_DIR


# 标准化评估数据集：query → 期望命中的 source_key 列表（按相关性降序）
EVAL_DATASET: list[dict[str, Any]] = [
    {
        "query": "爱弥斯的性格特点",
        "relevant_keys": ["自我介绍", "初奏", "凝音"],
    },
    {
        "query": "爱弥斯有什么烦恼？",
        "relevant_keys": ["爱弥斯的烦恼"],
    },
    {
        "query": "战斗时会说什么？",
        "relevant_keys": ["共鸣技能", "共鸣解放", "普攻", "重击"],
    },
    {
        "query": "关于莫宁",
        "relevant_keys": ["关于莫宁"],
    },
    {
        "query": "爱弥斯喜欢什么食物？",
        "relevant_keys": ["喜欢的食物"],
    },
    {
        "query": "共鸣技能释放时",
        "relevant_keys": ["共鸣技能"],
    },
    {
        "query": "爱弥斯的心声",
        "relevant_keys": ["心声"],
    },
    {
        "query": "突破后的感受",
        "relevant_keys": ["突破"],
    },
    {
        "query": "爱弥斯的抱负",
        "relevant_keys": ["抱负和理想"],
    },
    {
        "query": "爱弥斯的喜好",
        "relevant_keys": ["爱弥斯的喜好"],
    },
]


def mrr_at_k(results: list[dict[str, Any]], relevant_keys: list[str], k: int) -> float:
    """MRR@k: 第一个相关结果的排名倒数。"""
    for i, r in enumerate(results[:k]):
        source_key = r["metadata"].get("source_key", "")
        if any(key in source_key for key in relevant_keys):
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(results: list[dict[str, Any]], relevant_keys: list[str], k: int) -> float:
    """Recall@k: 前k个结果中命中的相关文档比例。"""
    if not relevant_keys:
        return 0.0
    hits = 0
    for r in results[:k]:
        source_key = r["metadata"].get("source_key", "")
        if any(key in source_key for key in relevant_keys):
            hits += 1
    return hits / len(relevant_keys)


def ndcg_at_k(results: list[dict[str, Any]], relevant_keys: list[str], k: int) -> float:
    """NDCG@k: 归一化折损累积增益。"""
    dcg = 0.0
    for i, r in enumerate(results[:k]):
        source_key = r["metadata"].get("source_key", "")
        if any(key in source_key for key in relevant_keys):
            dcg += 1.0 / math.log2(i + 2)

    # 理想排序：所有相关文档排最前
    idcg = 0.0
    for i in range(min(len(relevant_keys), k)):
        idcg += 1.0 / math.log2(i + 2)

    return dcg / idcg if idcg > 0 else 0.0


def run_evaluation(k: int = 3) -> dict[str, float]:
    """运行完整评估，返回各指标均值。"""
    store = MultiCollectionStore(persist_directory=VECTOR_DB_DIR)

    mrr_scores: list[float] = []
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for item in EVAL_DATASET:
        results = store.hybrid_retrieve(item["query"], top_k=k)
        mrr_scores.append(mrr_at_k(results, item["relevant_keys"], k))
        recall_scores.append(recall_at_k(results, item["relevant_keys"], k))
        ndcg_scores.append(ndcg_at_k(results, item["relevant_keys"], k))

    return {
        f"MRR@{k}": sum(mrr_scores) / len(mrr_scores),
        f"Recall@{k}": sum(recall_scores) / len(recall_scores),
        f"NDCG@{k}": sum(ndcg_scores) / len(ndcg_scores),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="检索质量评估")
    parser.add_argument("--k", type=int, default=3, help="评估的 top-k 值")
    args = parser.parse_args()

    store = MultiCollectionStore(persist_directory=VECTOR_DB_DIR)

    print(f"检索质量评估 (k={args.k})")
    print("=" * 60)

    mrr_scores: list[float] = []
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for item in EVAL_DATASET:
        results = store.hybrid_retrieve(item["query"], top_k=args.k)
        m = mrr_at_k(results, item["relevant_keys"], args.k)
        r = recall_at_k(results, item["relevant_keys"], args.k)
        n = ndcg_at_k(results, item["relevant_keys"], args.k)
        mrr_scores.append(m)
        recall_scores.append(r)
        ndcg_scores.append(n)

        hit_keys = []
        for res in results:
            sk = res["metadata"].get("source_key", "")
            if any(key in sk for key in item["relevant_keys"]):
                hit_keys.append(sk)

        print(f"\nQ: {item['query']}")
        print(f"  MRR={m:.3f}  Recall={r:.3f}  NDCG={n:.3f}  hits={hit_keys}")

    print(f"\n{'=' * 60}")
    print(f"均值: MRR@{args.k}={sum(mrr_scores)/len(mrr_scores):.3f}  "
          f"Recall@{args.k}={sum(recall_scores)/len(recall_scores):.3f}  "
          f"NDCG@{args.k}={sum(ndcg_scores)/len(ndcg_scores):.3f}")


if __name__ == "__main__":
    main()
