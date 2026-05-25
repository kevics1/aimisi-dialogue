from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.database.attr_extractor import compute_attribute_boost
from src.database.retrieval import compute_filename_score, compute_keyword_overlap, hybrid_score, tokenize as _tokenize
from src.paths import EMBEDDING_MODEL_DIR

try:
    import chromadb  # type: ignore
    from chromadb.config import Settings  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    chromadb = None
    Settings = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None


def _cosine_similarity(lhs: list[float], rhs: list[float]) -> float:
    dot = sum(a * b for a, b in zip(lhs, rhs))
    lhs_norm = math.sqrt(sum(a * a for a in lhs))
    rhs_norm = math.sqrt(sum(b * b for b in rhs))
    if lhs_norm == 0.0 or rhs_norm == 0.0:
        return 0.0
    return dot / (lhs_norm * rhs_norm)


class EmbeddingProvider:
    """默认使用 SentenceTransformer 语义嵌入，优先从本地路径加载，AIMISI_USE_HASH_EMBEDDING=1 时降级为哈希嵌入。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        local_model_path: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self._st_model = None
        logger = logging.getLogger(__name__)
        use_hash = os.getenv("AIMISI_USE_HASH_EMBEDDING", "0").strip() == "1"
        if not use_hash and SentenceTransformer is not None:
            # 优先级：环境变量 > 传入参数 > 默认本地路径(EMBEDDING_MODEL_DIR)
            env_path = os.getenv("AIMISI_EMBEDDING_MODEL_PATH", "").strip()
            load_path = env_path or (str(local_model_path) if local_model_path else "") or str(EMBEDDING_MODEL_DIR)
            if Path(load_path).exists():
                self._st_model = SentenceTransformer(load_path)
            else:
                try:
                    self._st_model = SentenceTransformer(model_name)
                except Exception as exc:
                    logger.warning(
                        "无法加载嵌入模型 %s（%s），降级为哈希嵌入。"
                        "可运行 python scripts/download_embedding_model.py 下载模型到本地。",
                        model_name, exc,
                    )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._st_model is not None:
            vectors = self._st_model.encode(texts, normalize_embeddings=True)
            return [vec.tolist() for vec in vectors]
        return [self._hash_embedding(text) for text in texts]

    def _hash_embedding(self, text: str, dim: int = 512) -> list[float]:
        vec = [0.0] * dim
        for idx, ch in enumerate(text):
            slot = (ord(ch) * 131 + idx * 17) % dim
            vec[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]


@dataclass
class MemoryRecord:
    id: str
    text: str
    metadata: dict[str, Any]
    embedding: list[float]


class ChromaMemoryStore:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "aimisi_memories",
        embedding_model_name: str = "BAAI/bge-small-zh-v1.5",
        chromadb_client: Any = None,
        embedder: EmbeddingProvider | None = None,
        local_model_path: str | Path | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder = embedder if embedder is not None else EmbeddingProvider(embedding_model_name, local_model_path)
        self._use_chromadb = chromadb is not None
        self._json_path = self.persist_directory / f"{collection_name}.json"
        self._json_records: list[MemoryRecord] = []
        self._external_client = chromadb_client

        if self._use_chromadb:
            self._init_chromadb_collection()
        else:
            self._load_json_records()

    def _init_chromadb_collection(self) -> None:
        assert chromadb is not None
        if self._external_client is not None:
            self.client = self._external_client
        elif hasattr(chromadb, "PersistentClient"):
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        else:
            if Settings is None:
                raise RuntimeError("chromadb Settings 不可用")
            self.client = chromadb.Client(
                Settings(chroma_db_impl="duckdb+parquet", persist_directory=str(self.persist_directory))
            )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_json_records(self) -> None:
        if not self._json_path.exists():
            self._json_records = []
            return
        with self._json_path.open("r", encoding="utf-8") as fp:
            raw = json.load(fp)
        self._json_records = [MemoryRecord(**item) for item in raw]

    def _save_json_records(self) -> None:
        serializable = [
            {"id": rec.id, "text": rec.text, "metadata": rec.metadata, "embedding": rec.embedding}
            for rec in self._json_records
        ]
        with self._json_path.open("w", encoding="utf-8") as fp:
            json.dump(serializable, fp, ensure_ascii=False, indent=2)

    def reset(self) -> None:
        if self._use_chromadb:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return
        self._json_records = []
        self._save_json_records()

    def add_memories(self, memories: list[dict[str, Any]]) -> int:
        if not memories:
            return 0
        texts = [str(mem["text"]) for mem in memories]
        embeddings = self.embedder.encode(texts)
        ids = [str(mem["id"]) for mem in memories]
        metadatas = [dict(mem.get("metadata", {})) for mem in memories]

        if self._use_chromadb:
            self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
            return len(memories)

        self._json_records.extend(
            MemoryRecord(id=ids[i], text=texts[i], metadata=metadatas[i], embedding=embeddings[i])
            for i in range(len(memories))
        )
        self._save_json_records()
        return len(memories)

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = 5,
        character_id: str | None = None,
        weight_vector: float = 0.7,
        weight_keyword: float = 0.3,
    ) -> list[dict[str, Any]]:
        query_embedding = self.embedder.encode([query])[0]
        query_tokens = _tokenize(query)

        if self._use_chromadb:
            where = {"character_id": character_id} if character_id else None
            raw = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=max(top_k * 4, top_k),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            docs = raw.get("documents", [[]])[0]
            metadatas = raw.get("metadatas", [[]])[0]
            distances = raw.get("distances", [[]])[0]
            candidates = [
                {"text": docs[i], "metadata": metadatas[i], "distance": float(distances[i])}
                for i in range(len(docs))
            ]
        else:
            candidates = []
            for rec in self._json_records:
                if character_id and rec.metadata.get("character_id") != character_id:
                    continue
                similarity = _cosine_similarity(query_embedding, rec.embedding)
                candidates.append({"text": rec.text, "metadata": rec.metadata, "distance": 1.0 - similarity})

        scored: list[dict[str, Any]] = []
        for item in candidates:
            metadata = dict(item["metadata"] or {})
            vector_sim = 1.0 - float(item["distance"])
            doc_tokens = _tokenize(str(item.get("text", "")))
            keyword_overlap = compute_keyword_overlap(query_tokens, doc_tokens)
            attribute_boost = compute_attribute_boost(query, metadata)
            filename_score = compute_filename_score(query, metadata.get("source_key", ""))
            importance = float(metadata.get("importance_score", 0.0))
            final_score = hybrid_score(vector_sim, keyword_overlap, attribute_boost, filename_score, importance)
            scored.append({"text": item["text"], "metadata": metadata, "score": final_score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

