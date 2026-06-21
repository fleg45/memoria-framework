import asyncio
import json

from memoria.config import RedisStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class RedisStore(AbstractMemoryStore):
    """Redis 存储引擎，适用于 L1（工作记忆）和 L2（短期记忆）层。

    Hash 存完整 record，Sorted Set 做时间索引，原生 TTL。
    依赖 redis-py >= 5.0。
    """

    def __init__(self, config: RedisStoreConfig | None = None):
        self.config = config or RedisStoreConfig()
        self._client = None

    async def initialize(self) -> None:
        try:
            import redis.asyncio as aioredis
        except ImportError:
            raise ImportError("redis>=5.0 required for RedisStore. pip install memoria[redis]")
        self._client = aioredis.Redis(
            host=self.config.host,
            port=self.config.port,
            db=self.config.db,
            password=self.config.password or None,
            decode_responses=False,
        )

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None

    def _hash_key(self, layer: str, memory_id: str) -> str:
        return f"memoria:{layer}:{memory_id}"

    def _hash_key_by_hash(self, layer: str, content_hash: str) -> str:
        return f"memoria:{layer}:hash:{content_hash}"

    def _timeline_key(self, layer: str) -> str:
        return f"memoria:{layer}:timeline"

    async def _find_by_hash(self, layer: str, content_hash: str) -> str | None:
        mid = await self._client.get(self._hash_key_by_hash(layer, content_hash))
        return mid.decode("utf-8") if mid else None

    async def insert(self, record: MemoryRecord) -> str:
        if self._client is None:
            await self.initialize()
        layer = record.layer

        if record.content_hash:
            existing = await self._find_by_hash(layer, record.content_hash)
            if existing:
                return existing

        data = record.to_dict()
        hkey = self._hash_key(layer, record.memory_id)

        async with self._client.pipeline(transaction=True) as pipe:
            pipe.hset(hkey, mapping={k: json.dumps(v) if not isinstance(v, str) else v
                         for k, v in data.items()})
            pipe.zadd(self._timeline_key(layer),
                      {record.memory_id: record.created_at.timestamp()})
            if self.config.ttl_seconds > 0:
                pipe.expire(hkey, self.config.ttl_seconds)
            if record.content_hash:
                pipe.set(self._hash_key_by_hash(layer, record.content_hash),
                         record.memory_id, ex=self.config.ttl_seconds or None)
            await pipe.execute()

        return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        ids = []
        async with self._client.pipeline(transaction=False) as pipe:
            for record in records:
                data = record.to_dict()
                hkey = self._hash_key(record.layer, record.memory_id)
                pipe.hset(hkey, mapping={k: json.dumps(v) if not isinstance(v, str) else v
                             for k, v in data.items()})
                pipe.zadd(self._timeline_key(record.layer),
                          {record.memory_id: record.created_at.timestamp()})
                if self.config.ttl_seconds > 0:
                    pipe.expire(hkey, self.config.ttl_seconds)
                ids.append(record.memory_id)
            await pipe.execute()
        return ids

    async def update(self, record: MemoryRecord) -> bool:
        existing = await self.get(record.memory_id)
        if existing is None:
            return False
        if existing.version != record.version:
            return False
        record.version += 1
        await self.insert(record)
        return True

    async def get(self, memory_id: str) -> MemoryRecord | None:
        # Search all possible layers since we don't know which one it's in
        import redis.asyncio as aioredis
        keys = await self._client.keys(f"memoria:*:{memory_id}")
        if not keys:
            return None
        hkey = keys[0]
        data = await self._client.hgetall(hkey)
        if not data:
            return None
        return self._decode_record(data)

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        results = []
        for mid in memory_ids:
            r = await self.get(mid)
            if r is not None:
                results.append(r)
        return results

    async def delete(self, memory_id: str) -> bool:
        keys = await self._client.keys(f"memoria:*:{memory_id}")
        if not keys:
            return False
        async with self._client.pipeline(transaction=True) as pipe:
            for key in keys:
                pipe.delete(key)
            for layer_key in await self._client.keys("memoria:*:timeline"):
                pipe.zrem(layer_key, memory_id)
            await pipe.execute()
        return True

    async def delete_batch(self, memory_ids: list[str]) -> int:
        count = 0
        for mid in memory_ids:
            if await self.delete(mid):
                count += 1
        return count

    async def count(self, filters: dict | None = None) -> int:
        total = 0
        for layer_key in await self._client.keys("memoria:*:timeline"):
            total += await self._client.zcard(layer_key)
        return total

    async def size_bytes(self) -> int:
        total = 0
        for key in await self._client.keys("memoria:*:*"):
            if b":hash:" in key or b":timeline" in key:
                continue
            size = await self._client.memory_usage(key)
            if size:
                total += size
        return total

    async def list_all(self, limit: int = 100, offset: int = 0,
                       filters: dict | None = None) -> list[MemoryRecord]:
        results = []
        for layer_key in await self._client.keys("memoria:*:timeline"):
            mids = await self._client.zrevrange(layer_key, 0, -1)
            for mid in mids:
                mid_str = mid.decode("utf-8") if isinstance(mid, bytes) else mid
                record = await self.get(mid_str)
                if record and (not filters or self._match_filters(record, filters)):
                    results.append(record)
        results.sort(key=lambda r: r.created_at, reverse=True)
        return results[offset:offset + limit]

    def _decode_record(self, data: dict) -> MemoryRecord:
        decoded = {}
        for k, v in data.items():
            key = k.decode("utf-8") if isinstance(k, bytes) else k
            val = v.decode("utf-8") if isinstance(v, bytes) else v
            try:
                decoded[key] = json.loads(val)
            except (json.JSONDecodeError, TypeError):
                decoded[key] = val
        return MemoryRecord.from_dict(decoded)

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
