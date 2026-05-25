"""多 Collection 管理：按记忆类型分离存储，加权融合检索。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.database.chroma_db import ChromaMemoryStore


@dataclass
class CollectionConfig:
    """单个 Collection 的配置。"""

    name: str
    importance_weight: float
    chunk_strategy: str
    top_k: int
    max_chunk_length: int = 300


COLLECTION_CONFIGS: dict[str, CollectionConfig] = {
    "character_profile": CollectionConfig(
        name="character_profile",
        importance_weight=1.0,
        chunk_strategy="semantic",
        top_k=2,
        max_chunk_length=300,
    ),
    "personality_voice": CollectionConfig(
        name="personality_voice",
        importance_weight=0.8,
        chunk_strategy="semantic",
        top_k=3,
        max_chunk_length=300,
    ),
    "battle_voice": CollectionConfig(
        name="battle_voice",
        importance_weight=0.6,
        chunk_strategy="fixed_short",
        top_k=1,
        max_chunk_length=150,
    ),
    "other_voice": CollectionConfig(
        name="other_voice",
        importance_weight=0.7,
        chunk_strategy="semantic",
        top_k=2,
        max_chunk_length=300,
    ),
    "character_story": CollectionConfig(
        name="character_story",
        importance_weight=0.9,
        chunk_strategy="semantic",
        top_k=2,
        max_chunk_length=300,
    ),
}

# memory_type → Collection name 映射
_MEMORY_TYPE_TO_COLLECTION: dict[str, str] = {
    "character_basic": "character_profile",
    "character_profile": "character_profile",
    "precious_items": "character_profile",
    "personality_voice": "personality_voice",
    "battle_voice": "battle_voice",
    "other_voice": "other_voice",
    "character_story": "character_story",
}


class MultiCollectionStore:
    """管理多个 ChromaMemoryStore 实例，按 memory_type 路由。"""

    def __init__(
        self,
        persist_directory: Path | str,
        embedding_model_name: str = "BAAI/bge-small-zh-v1.5",
        local_model_path: Path | str | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self._stores: dict[str, ChromaMemoryStore] = {}
        # 共享单个 EmbeddingProvider，避免 5 个 store 各自加载模型
        from src.database.chroma_db import EmbeddingProvider
        self._shared_embedder = EmbeddingProvider(embedding_model_name, local_model_path)
        # 共享单个 ChromaDB PersistentClient，避免多客户端锁定冲突
        self._shared_client = self._create_shared_client()
        for cfg in COLLECTION_CONFIGS.values():
            self._stores[cfg.name] = ChromaMemoryStore(
                persist_directory=self.persist_directory,
                collection_name=cfg.name,
                embedding_model_name=embedding_model_name,
                chromadb_client=self._shared_client,
                embedder=self._shared_embedder,
            )

    def _create_shared_client(self):
        """创建共享的 ChromaDB PersistentClient。"""
        try:
            import chromadb
            if hasattr(chromadb, "PersistentClient"):
                return chromadb.PersistentClient(path=str(self.persist_directory))
        except ImportError:
            pass
        return None

    def add_memories(self, memories: list[dict[str, Any]]) -> int:
        """按 memory_type 路由到对应 Collection。"""
        by_collection: dict[str, list[dict[str, Any]]] = {}
        for m in memories:
            mt = m.get("metadata", {}).get("memory_type", "")
            coll_name = _MEMORY_TYPE_TO_COLLECTION.get(mt, "character_profile")
            by_collection.setdefault(coll_name, []).append(m)

        total = 0
        for coll_name, items in by_collection.items():
            store = self._stores[coll_name]
            total += store.add_memories(items)
        return total

    def reset(self) -> None:
        """重置所有 Collection。"""
        for store in self._stores.values():
            store.reset()

    def hybrid_retrieve(
        self, query: str, top_k: int = 5, character_id: str = "aimisi"
    ) -> list[dict[str, Any]]:
        """多路检索 + importance_weight 加权 + 融合排序。"""
        all_results: list[dict[str, Any]] = []

        for coll_name, store in self._stores.items():
            cfg = COLLECTION_CONFIGS[coll_name]
            results = store.hybrid_retrieve(query, top_k=cfg.top_k, character_id=character_id)
            for r in results:
                r["score"] *= cfg.importance_weight
                all_results.append(r)

        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results[:top_k]
