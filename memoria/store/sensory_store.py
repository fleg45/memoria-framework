import asyncio
import time
from collections import deque
from typing import Callable

from memoria.config import SensoryStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class SensoryMemoryStore(AbstractMemoryStore):
    """L0 感官记忆存储，基于 collections.deque 的极速缓冲。

    仅支持右侧追加（insert）和左侧自动丢弃（超容量）。
    不支持 update 和随机读写，不参与检索引擎。
    flush() 将全部缓冲提升到 L1。
    """

    def __init__(self, config: SensoryStoreConfig | None = None):
        self.config = config or SensoryStoreConfig()
        self._deque: deque[MemoryRecord] = deque(maxlen=self.config.capacity)
        self._lock = asyncio.Lock()
        self.on_discard: Callable | None = None

    async def initialize(self) -> None:
        self._deque.clear()

    async def close(self) -> None:
        self._deque.clear()

    async def insert(self, record: MemoryRecord) -> str:
        async with self._lock:
            self._evict_expired()
            if len(self._deque) >= self.config.capacity:
                old = self._deque.popleft()
                if self.on_discard:
                    result = self.on_discard(old)
                    if asyncio.iscoroutine(result):
                        await result
            self._deque.append(record)
            return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        return [await self.insert(r) for r in records]

    async def update(self, record: MemoryRecord) -> bool:
        return False  # L0 is append-only

    async def get(self, memory_id: str) -> MemoryRecord | None:
        async with self._lock:
            self._evict_expired()
            for r in self._deque:
                if r.memory_id == memory_id and not self._is_expired(r):
                    return r
            return None

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        results = []
        for mid in memory_ids:
            r = await self.get(mid)
            if r is not None:
                results.append(r)
        return results

    async def delete(self, memory_id: str) -> bool:
        async with self._lock:
            for i, r in enumerate(self._deque):
                if r.memory_id == memory_id:
                    del self._deque[i]
                    return True
            return False

    async def delete_batch(self, memory_ids: list[str]) -> int:
        count = 0
        for mid in memory_ids:
            if await self.delete(mid):
                count += 1
        return count

    async def count(self, filters: dict | None = None) -> int:
        async with self._lock:
            self._evict_expired()
            if filters is None:
                return len(self._deque)
            return sum(1 for r in self._deque if self._match_filters(r, filters))

    async def size_bytes(self) -> int:
        async with self._lock:
            return sum(r.content_size_bytes for r in self._deque)

    async def list_all(self, limit: int = 100, offset: int = 0,
                       filters: dict | None = None) -> list[MemoryRecord]:
        async with self._lock:
            self._evict_expired()
            records = list(self._deque)
            if filters:
                records = [r for r in records if self._match_filters(r, filters)]
            return records[offset:offset + limit]

    async def flush(self) -> list[MemoryRecord]:
        """将所有缓冲记忆提升到 L1，清空 L0。"""
        async with self._lock:
            records = list(self._deque)
            self._deque.clear()
            return records

    # ── 内部方法 ──

    @staticmethod
    def _match_filters(record: MemoryRecord, filters: dict) -> bool:
        for key, value in filters.items():
            actual = getattr(record, key, None)
            if isinstance(value, list):
                if isinstance(actual, list):
                    if not (set(value) & set(actual)):
                        return False
                elif actual not in value:
                    return False
            elif actual != value:
                return False
        return True

    def _is_expired(self, record: MemoryRecord) -> bool:
        if self.config.ttl_seconds <= 0:
            return False
        age = time.time() - record.created_at.timestamp()
        return age > self.config.ttl_seconds

    def _evict_expired(self) -> None:
        self._deque = deque(
            [r for r in self._deque if not self._is_expired(r)],
            maxlen=self.config.capacity,
        )
