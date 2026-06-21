import asyncio
import time
from collections import OrderedDict

from memoria.config import DictStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class DictStore(AbstractMemoryStore):
    """纯内存存储引擎，适用于 L0（感官记忆）和 L1（工作记忆）层。

    内部使用 OrderedDict + asyncio.Lock 保证基本并发安全。
    超容量时按 strength × attention_weight 淘汰最弱记忆，
    过期记忆惰性删除（在访问时检查 TTL）。
    """

    def __init__(self, config: DictStoreConfig | None = None):
        self.config = config or DictStoreConfig()
        self._data: OrderedDict[str, MemoryRecord] = OrderedDict()
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """清空所有数据，准备接收新记忆。"""
        self._data.clear()

    async def close(self) -> None:
        """关闭存储，清空所有数据。"""
        self._data.clear()

    async def insert(self, record: MemoryRecord) -> str:
        """插入一条记忆记录。

        先驱逐过期条目，再通过 content_hash 去重，
        超容量时按 strength × attention_weight 淘汰最弱者。

        Returns:
            memory_id（如果已存在同 content_hash 的记录则返回已有的）。
        """
        async with self._lock:
            self._evict_expired()
            if record.content_hash:
                for existing in self._data.values():
                    if existing.content_hash == record.content_hash:
                        return existing.memory_id
            self._data[record.memory_id] = record
            self._data.move_to_end(record.memory_id, last=True)
            self._evict_overflow()
            return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        """批量插入，逐条调用 insert()。"""
        ids = []
        for r in records:
            mid = await self.insert(r)
            ids.append(mid)
        return ids

    async def update(self, record: MemoryRecord) -> bool:
        """乐观锁更新。version 不匹配返回 False，匹配则 version+1 并写入。"""
        async with self._lock:
            existing = self._data.get(record.memory_id)
            if existing is None:
                return False
            if existing.version != record.version:
                return False
            record.version += 1
            self._data[record.memory_id] = record
            return True

    async def get(self, memory_id: str) -> MemoryRecord | None:
        """按 ID 获取记忆，过期记录自动删除并返回 None。"""
        async with self._lock:
            self._evict_expired()
            record = self._data.get(memory_id)
            if record is None:
                return None
            if self._is_expired(record):
                del self._data[memory_id]
                return None
            return record

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        """批量获取记忆，跳过 None 结果。"""
        results = []
        for mid in memory_ids:
            r = await self.get(mid)
            if r is not None:
                results.append(r)
        return results

    async def delete(self, memory_id: str) -> bool:
        """删除指定记忆，返回是否成功。"""
        async with self._lock:
            if memory_id in self._data:
                del self._data[memory_id]
                return True
            return False

    async def delete_batch(self, memory_ids: list[str]) -> int:
        """批量删除，返回实际删除数量。"""
        count = 0
        for mid in memory_ids:
            if await self.delete(mid):
                count += 1
        return count

    async def count(self, filters: dict | None = None) -> int:
        """统计记录数量，可选按字段值过滤。"""
        async with self._lock:
            self._evict_expired()
            if filters is None:
                return len(self._data)
            return sum(1 for r in self._data.values() if self._match_filters(r, filters))

    async def size_bytes(self) -> int:
        """估算当前存储中所有 content 的总字节数。"""
        async with self._lock:
            return sum(r.content_size_bytes for r in self._data.values())

    async def list_all(
        self,
        limit: int = 100,
        offset: int = 0,
        filters: dict | None = None,
    ) -> list[MemoryRecord]:
        """分页列出记录，用于 maintenance 批量操作。

        Args:
            limit: 每页最大条数。
            offset: 跳过的记录数。
            filters: 可选的字段过滤条件。
        """
        async with self._lock:
            self._evict_expired()
            records = list(self._data.values())
            if filters:
                records = [r for r in records if self._match_filters(r, filters)]
            return records[offset : offset + limit]

    # ── 内部方法 ──

    @staticmethod
    def _match_filters(record: MemoryRecord, filters: dict) -> bool:
        """检查记录是否匹配所有过滤条件。

        列表类型的过滤值要求 record 字段在其中之一（标量字段）
        或两者有交集（列表字段如 tags）。
        """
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
        """检查记录的 TTL 是否已过期（惰性检查）。"""
        if self.config.ttl_seconds <= 0:
            return False
        age = time.time() - record.created_at.timestamp()
        return age > self.config.ttl_seconds

    def _evict_expired(self) -> None:
        """驱逐所有已过期的记录（惰性，在访问时调用）。"""
        expired = [mid for mid, r in self._data.items() if self._is_expired(r)]
        for mid in expired:
            del self._data[mid]

    def _evict_overflow(self) -> None:
        """驱逐超出容量上限的记录，按 strength × attention_weight × recency_factor 升序淘汰。"""
        now = time.time()

        def _score(record: MemoryRecord) -> float:
            last_ts = (record.last_accessed_at or record.created_at).timestamp()
            hours_since = max((now - last_ts) / 3600.0, 0.001)
            recency = 1.0 / (1.0 + hours_since)
            return record.strength * record.attention_weight * recency

        while len(self._data) > self.config.max_items:
            mid = min(self._data, key=lambda k: _score(self._data[k]))
            del self._data[mid]

        if self.config.max_size_bytes:
            while True:
                total = sum(r.content_size_bytes for r in self._data.values())
                if total <= self.config.max_size_bytes:
                    break
                if not self._data:
                    break
                mid = min(self._data, key=lambda k: _score(self._data[k]))
                del self._data[mid]
