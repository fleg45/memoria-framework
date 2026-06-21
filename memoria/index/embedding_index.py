from typing import Any

import numpy as np

from memoria.config import EmbeddingIndexConfig
from memoria.index.base import AbstractMemoryIndex
from memoria.record import MemoryRecord


class EmbeddingIndex(AbstractMemoryIndex):
    """向量检索引擎。

    支持两种模式：
    - numpy 本地模式（<10000 条）：brute-force cosine similarity
    - Qdrant 远端模式：QdrantClient 托管向量检索
    """

    def __init__(self, config: EmbeddingIndexConfig | None = None):
        self.config = config or EmbeddingIndexConfig()
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        self._records: dict[str, MemoryRecord] = {}
        self._qdrant_client = None

    async def initialize(self) -> None:
        if self.config.mode == "qdrant":
            try:
                from qdrant_client import QdrantClient
                from qdrant_client.models import Distance, VectorParams
            except ImportError:
                raise ImportError(
                    "qdrant-client required for Qdrant mode. pip install memoria[vector]"
                )
            self._qdrant_client = QdrantClient(
                host=self.config.qdrant_host,
                port=self.config.qdrant_port,
                api_key=self.config.qdrant_api_key,
            )

    async def close(self) -> None:
        if self._qdrant_client:
            self._qdrant_client.close()
            self._qdrant_client = None

    def _ensure_collection(self, layer: str) -> None:
        if self._qdrant_client is None:
            return
        from qdrant_client.models import Distance, VectorParams
        collection_name = f"memoria_{layer}"
        collections = [c.name for c in self._qdrant_client.get_collections().collections]
        if collection_name not in collections:
            self._qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.config.dimension,
                    distance=Distance.COSINE,
                ),
            )

    async def index(self, record: MemoryRecord) -> None:
        if record.embedding is None:
            return

        if self._qdrant_client:
            from qdrant_client.models import PointStruct
            self._ensure_collection(record.layer)
            self._qdrant_client.upsert(
                collection_name=f"memoria_{record.layer}",
                points=[PointStruct(
                    id=record.memory_id,
                    vector=record.embedding,
                    payload=record.to_dict(),
                )],
            )
            return

        if record.memory_id in self._records:
            await self.deindex(record.memory_id)

        vec = np.array(record.embedding, dtype=np.float32)
        if self._matrix is None:
            self._matrix = vec.reshape(1, -1)
        else:
            self._matrix = np.vstack([self._matrix, vec])
        self._ids.append(record.memory_id)
        self._records[record.memory_id] = record

    async def deindex(self, memory_id: str) -> None:
        if self._qdrant_client:
            # We don't know the layer, try deletion against likely collections
            # In practice, the caller tracks layers
            return

        if memory_id not in self._records:
            return
        idx = self._ids.index(memory_id)
        if self._matrix.shape[0] == 1:
            self._matrix = None
        else:
            self._matrix = np.delete(self._matrix, idx, axis=0)
        self._ids.pop(idx)
        del self._records[memory_id]

    async def search(
        self,
        query: Any,
        filters: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[tuple[str, float]]:
        query_vec = self._extract_query_vec(query)
        if query_vec is None:
            return []

        if self._qdrant_client:
            return await self._search_qdrant(query_vec, filters, limit, offset)

        return self._search_numpy(query_vec, filters, limit, offset)

    def _extract_query_vec(self, query: Any) -> np.ndarray | None:
        if isinstance(query, np.ndarray):
            return query.astype(np.float32)
        if isinstance(query, list):
            return np.array(query, dtype=np.float32)
        if isinstance(query, MemoryRecord) and query.embedding:
            return np.array(query.embedding, dtype=np.float32)
        return None

    def _search_numpy(self, query_vec: np.ndarray, filters: dict | None,
                      limit: int, offset: int) -> list[tuple[str, float]]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []

        # Cosine similarity via dot product on L2-normalized vectors
        norms = np.linalg.norm(self._matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized = self._matrix / norms
        q_norm = np.linalg.norm(query_vec)
        if q_norm == 0:
            return []
        q_normalized = query_vec / q_norm
        scores = np.dot(normalized, q_normalized)

        ranked = sorted(
            [
                (self._ids[i], float(scores[i]))
                for i in range(len(self._ids))
                if not filters or self._match_filters(self._records[self._ids[i]], filters)
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[offset:offset + limit]

    async def _search_qdrant(self, query_vec: np.ndarray, filters: dict | None,
                             limit: int, offset: int) -> list[tuple[str, float]]:
        # Search across all known collections
        results = []
        collections = [c.name for c in self._qdrant_client.get_collections().collections]
        for coll in collections:
            if not coll.startswith("memoria_"):
                continue
            layer = coll.replace("memoria_", "")
            qdrant_filter = self._build_qdrant_filter(filters) if filters else None
            hits = self._qdrant_client.search(
                collection_name=coll,
                query_vector=query_vec.tolist(),
                limit=limit + offset,
                query_filter=qdrant_filter,
            )
            for hit in hits:
                results.append((str(hit.id), float(hit.score)))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[offset:offset + limit]

    def _build_qdrant_filter(self, filters: dict):
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        conditions = []
        for key, value in filters.items():
            if isinstance(value, list):
                continue  # Qdrant filter for list values is more complex
            conditions.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )
        return Filter(must=conditions) if conditions else None

    async def clear(self) -> None:
        if self._qdrant_client:
            collections = [c.name for c in self._qdrant_client.get_collections().collections]
            for coll in collections:
                if coll.startswith("memoria_"):
                    self._qdrant_client.delete_collection(coll)
            return

        self._matrix = None
        self._ids.clear()
        self._records.clear()

    @staticmethod
    def _match_filters(record: MemoryRecord, filters: dict) -> bool:
        for key, value in filters.items():
            actual = getattr(record, key, None)
            if isinstance(value, list):
                if actual not in value:
                    return False
            elif actual != value:
                return False
        return True
