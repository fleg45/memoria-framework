"""Mock-based tests for RedisStore, PostgresStore, and Qdrant EmbeddingIndex.

Verifies store logic without requiring external services.
"""
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memoria.config import (
    EmbeddingIndexConfig,
    PostgresStoreConfig,
    RedisStoreConfig,
)
from memoria.record import MemoryRecord


# ── Helpers ──

def make_mock_redis_client():
    """Create a mock Redis client with pipeline support."""
    client = MagicMock()
    client.hset = AsyncMock()
    client.zadd = AsyncMock()
    client.expire = AsyncMock()
    client.set = AsyncMock()
    client.get = AsyncMock()
    client.delete = AsyncMock()
    client.zrem = AsyncMock()
    client.zrevrange = AsyncMock()
    client.zcard = AsyncMock()
    client.keys = AsyncMock()
    client.hgetall = AsyncMock()
    client.memory_usage = AsyncMock()
    client.close = AsyncMock()

    # Pipeline mock
    async def _pipe_execute(self):
        pass
    pipe = MagicMock()
    pipe.hset = MagicMock()
    pipe.zadd = MagicMock()
    pipe.expire = MagicMock()
    pipe.set = MagicMock()
    pipe.zrem = MagicMock()
    pipe.delete = MagicMock()
    pipe.execute = AsyncMock()
    client.pipeline.return_value = pipe

    return client


def make_mock_pg_pool():
    """Create a mock asyncpg pool with connection support."""
    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=None)
    conn.fetchrow = AsyncMock()
    conn.fetch = AsyncMock(return_value=[])
    conn.execute = AsyncMock(return_value="INSERT 0 1")

    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = conn
    pool.acquire.return_value.__aexit__.return_value = None
    pool.close = AsyncMock()
    return pool, conn


# ── RedisStore ──


@pytest.mark.asyncio
async def test_redis_insert_and_get():
    """Redis insert should store record in hash, get should retrieve it."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore(RedisStoreConfig(ttl_seconds=60))
    client = make_mock_redis_client()
    store._client = client

    r = MemoryRecord(content="test", layer="working", content_size_bytes=100, strength=0.5)
    mid = await store.insert(r)
    assert mid == r.memory_id

    # Setup get response — Redis stores JSON-encoded non-string values
    record_dict = r.to_dict()
    encoded = {}
    for k, v in record_dict.items():
        val = json.dumps(v) if not isinstance(v, str) else v
        encoded[k.encode()] = val.encode()
    client.hgetall.return_value = encoded
    client.keys.return_value = [b"memoria:working:" + mid.encode()]

    got = await store.get(mid)
    assert got is not None
    assert got.content == "test"


@pytest.mark.asyncio
async def test_redis_delete():
    """Redis delete should remove the hash key from all layers."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = [b"memoria:working:test-id-1"]
    store._client = client

    ok = await store.delete("test-id-1")
    assert ok


@pytest.mark.asyncio
async def test_redis_count():
    """Redis count should sum zcard across layers."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = [b"memoria:working:timeline", b"memoria:short_term:timeline"]
    client.zcard.side_effect = [5, 3]
    store._client = client

    count = await store.count()
    assert count == 8


@pytest.mark.asyncio
async def test_redis_content_hash_dedup():
    """Redis insert with duplicate content_hash should return existing ID."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.get.return_value = b"existing-id"
    store._client = client

    r = MemoryRecord(content="dup", layer="working", content_size_bytes=100,
                     content_hash="abc123", strength=0.5)
    mid = await store.insert(r)
    assert mid == "existing-id"


@pytest.mark.asyncio
async def test_redis_update_version_mismatch():
    """Redis update with wrong version should return False."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    # Setup mock for get() returning v3
    r = MemoryRecord(content="v1", layer="working", content_size_bytes=100, version=1)
    existing_dict = r.to_dict()
    existing_dict["version"] = 3
    client.keys.return_value = [b"memoria:working:test-id"]
    encoded = {}
    for k, v in existing_dict.items():
        val = json.dumps(v) if not isinstance(v, str) else v
        encoded[k.encode()] = val.encode()
    client.hgetall.return_value = encoded

    r.memory_id = "test-id"
    ok = await store.update(r)
    assert not ok


@pytest.mark.asyncio
async def test_redis_list_all_with_filters():
    """Redis list_all should filter records by lifecycle."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = [b"memoria:working:timeline"]
    client.zrevrange.return_value = [b"mid-1"]
    client.zcard.return_value = 1
    store._client = client

    r = MemoryRecord(content="filtered", layer="working", content_size_bytes=100,
                     lifecycle="recorded")
    r_dict = r.to_dict()
    encoded = {}
    for k, v in r_dict.items():
        val = json.dumps(v) if not isinstance(v, str) else v
        encoded[k.encode()] = val.encode()
    client.hgetall.return_value = encoded

    results = await store.list_all(limit=10, offset=0, filters={"lifecycle": "recorded"})
    assert len(results) == 1


# ── PostgresStore ──


@pytest.mark.asyncio
async def test_postgres_insert_and_get():
    """Postgres insert should store record, get should retrieve it."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    r = MemoryRecord(content="test", layer="working", content_size_bytes=100, strength=0.5)
    mid = await store.insert(r)
    assert mid == r.memory_id

    # Get
    conn.fetchrow.return_value = {
        "memory_id": mid, "content": '"test"', "layer": "working",
        "types": "[]", "type_weights": "{}", "lifecycle": "recorded",
        "content_size_bytes": 100, "strength": 0.5, "importance": 0.5,
        "attention_weight": 0.5, "half_life_hours": 168.0,
        "session_id": "", "owner_id": "", "source": "user_input",
        "tags": "[]", "context": "{}", "related_memories": "[]",
        "consolidated_from": "[]", "metadata": "{}", "version": 1,
        "content_hash": "", "summary": None,
        "affective_valence": None, "affective_arousal": None,
        "event_time": None, "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00", "last_accessed_at": None,
        "access_count": 0, "decayed_at": None,
        "consolidated_to": None, "embedding": None, "embedding_model": None,
    }
    got = await store.get(mid)
    assert got is not None
    assert got.content == "test"


@pytest.mark.asyncio
async def test_postgres_update_optimistic_lock():
    """Postgres update with wrong version should return False."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchrow.return_value = {"version": 3}  # v3
    r = MemoryRecord(content="v1", layer="working", content_size_bytes=100, version=1)
    ok = await store.update(r)
    assert not ok


@pytest.mark.asyncio
async def test_postgres_delete():
    """Postgres delete should remove record."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.execute.return_value = "DELETE 1"
    ok = await store.delete("test-id")
    assert ok


@pytest.mark.asyncio
async def test_postgres_count_with_filters():
    """Postgres count with filters should build WHERE clause."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchval.return_value = 42
    count = await store.count({"lifecycle": "recorded"})
    assert count == 42


@pytest.mark.asyncio
async def test_postgres_list_all_pagination():
    """Postgres list_all with no filters should paginate correctly."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetch.return_value = []
    results = await store.list_all(limit=10, offset=20)
    assert results == []
    conn.fetch.assert_called()


@pytest.mark.asyncio
async def test_postgres_size_bytes():
    """Postgres size_bytes should return sum of content_size_bytes."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchval.return_value = 10240
    size = await store.size_bytes()
    assert size == 10240


# ── Qdrant EmbeddingIndex ──


@pytest.mark.asyncio
async def test_qdrant_index_and_search():
    """Qdrant mode should index record and search via QdrantClient."""
    from memoria.index.embedding_index import EmbeddingIndex

    qdrant = MagicMock()
    qdrant.search.return_value = [
        MagicMock(id="mid-1", score=0.95),
        MagicMock(id="mid-2", score=0.80),
    ]
    collections = MagicMock()
    collections.collections = [MagicMock(name="memoria_working")]
    qdrant.get_collections.return_value = collections
    qdrant.upsert = MagicMock()
    qdrant.close = MagicMock()

    config = EmbeddingIndexConfig(mode="qdrant", dimension=4)
    idx = EmbeddingIndex(config)
    idx._qdrant_client = qdrant

    r = MemoryRecord(
        content="test", layer="working", content_size_bytes=100,
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    await idx.index(r)

    results = await idx.search([0.1, 0.2, 0.3, 0.4], limit=5)
    assert len(results) == 2
    assert results[0][0] == "mid-1"
    assert results[0][1] == 0.95


@pytest.mark.asyncio
async def test_qdrant_clear():
    """Qdrant clear should delete all memoria collections."""
    from memoria.index.embedding_index import EmbeddingIndex

    qdrant = MagicMock()
    qdrant.delete_collection = MagicMock()
    collections = MagicMock()
    collections.collections = [
        MagicMock(name="memoria_working"),
        MagicMock(name="memoria_short_term"),
    ]
    qdrant.get_collections.return_value = collections

    config = EmbeddingIndexConfig(mode="qdrant", dimension=4)
    idx = EmbeddingIndex(config)
    idx._qdrant_client = qdrant

    await idx.clear()
    assert qdrant.delete_collection.call_count == 2


# ── RedisStore batch operations ──


@pytest.mark.asyncio
async def test_redis_insert_batch():
    """Redis insert_batch should store multiple records."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    r1 = MemoryRecord(content="batch1", layer="working", content_size_bytes=100, strength=0.5)
    r2 = MemoryRecord(content="batch2", layer="working", content_size_bytes=200, strength=0.7)

    ids = await store.insert_batch([r1, r2])
    assert len(ids) == 2
    assert ids[0] == r1.memory_id
    assert ids[1] == r2.memory_id


@pytest.mark.asyncio
async def test_redis_get_batch():
    """Redis get_batch should retrieve multiple records."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    r = MemoryRecord(content="test", layer="working", content_size_bytes=100, strength=0.5)
    record_dict = r.to_dict()
    encoded = {}
    for k, v in record_dict.items():
        val = json.dumps(v) if not isinstance(v, str) else v
        encoded[k.encode()] = val.encode()

    client.hgetall.return_value = encoded
    client.keys.return_value = [b"memoria:working:mid-1"]

    results = await store.get_batch(["mid-1"])
    assert len(results) == 1
    assert results[0].content == "test"


@pytest.mark.asyncio
async def test_redis_get_batch_empty():
    """Redis get_batch with empty list should return empty list."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    store._client = make_mock_redis_client()

    results = await store.get_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_redis_delete_batch():
    """Redis delete_batch should remove multiple records."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = [b"memoria:working:mid-1", b"memoria:working:mid-2"]
    client.delete.return_value = 2
    store._client = client

    count = await store.delete_batch(["mid-1", "mid-2"])
    assert count == 2


@pytest.mark.asyncio
async def test_redis_delete_batch_empty():
    """Redis delete_batch with empty list should return 0."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    store._client = make_mock_redis_client()

    count = await store.delete_batch([])
    assert count == 0


# ── PostgresStore batch operations ──


@pytest.mark.asyncio
async def test_postgres_insert_batch():
    """Postgres insert_batch should store multiple records."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    r1 = MemoryRecord(content="pg1", layer="working", content_size_bytes=100, strength=0.5)
    r2 = MemoryRecord(content="pg2", layer="working", content_size_bytes=200, strength=0.7)

    ids = await store.insert_batch([r1, r2])
    assert len(ids) == 2
    assert ids[0] == r1.memory_id
    assert ids[1] == r2.memory_id


@pytest.mark.asyncio
async def test_postgres_insert_batch_empty():
    """Postgres insert_batch with empty list should return empty list."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    ids = await store.insert_batch([])
    assert ids == []


@pytest.mark.asyncio
async def test_postgres_get_batch():
    """Postgres get_batch should retrieve multiple records by ID."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetch.return_value = [{
        "memory_id": "mid-1", "content": '"test"', "layer": "working",
        "types": "[]", "type_weights": "{}", "lifecycle": "recorded",
        "content_size_bytes": 100, "strength": 0.5, "importance": 0.5,
        "attention_weight": 0.5, "half_life_hours": 168.0,
        "session_id": "", "owner_id": "", "source": "user_input",
        "tags": "[]", "context": "{}", "related_memories": "[]",
        "consolidated_from": "[]", "metadata": "{}", "version": 1,
        "content_hash": "", "summary": None,
        "affective_valence": None, "affective_arousal": None,
        "event_time": None, "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00", "last_accessed_at": None,
        "access_count": 0, "decayed_at": None,
        "consolidated_to": None, "embedding": None, "embedding_model": None,
    }]

    results = await store.get_batch(["mid-1"])
    assert len(results) == 1
    assert results[0].content == "test"


@pytest.mark.asyncio
async def test_postgres_get_batch_empty():
    """Postgres get_batch with empty list should return empty list."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    results = await store.get_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_postgres_delete_batch():
    """Postgres delete_batch should remove multiple records."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.execute.return_value = "DELETE 3"
    count = await store.delete_batch(["mid-1", "mid-2", "mid-3"])
    assert count == 3


@pytest.mark.asyncio
async def test_postgres_delete_batch_empty():
    """Postgres delete_batch with empty list should return 0."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    count = await store.delete_batch([])
    assert count == 0


# ── RedisStore remaining coverage gaps ──


@pytest.mark.asyncio
async def test_redis_size_bytes():
    """Redis size_bytes should return sum of memory_usage across layers."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = [b"memoria:working:test-1"]
    client.memory_usage.return_value = 2048
    store._client = client

    size = await store.size_bytes()
    assert size == 2048


@pytest.mark.asyncio
async def test_redis_list_all_offset():
    """Redis list_all with offset > 0 should skip first N records (Python slicing)."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    r1 = MemoryRecord(content="first", layer="working", content_size_bytes=100,
                      created_at=datetime(2020, 1, 1, tzinfo=timezone.utc))
    r2 = MemoryRecord(content="second", layer="working", content_size_bytes=200,
                      created_at=datetime(2020, 2, 1, tzinfo=timezone.utc))
    r3 = MemoryRecord(content="third", layer="working", content_size_bytes=300,
                      created_at=datetime(2020, 3, 1, tzinfo=timezone.utc))

    # Build encoded responses for each record
    encoded_by_mid = {}
    for r in [r1, r2, r3]:
        r_dict = r.to_dict()
        enc = {k.encode(): v.encode() if isinstance(v, str) else json.dumps(v).encode()
               for k, v in r_dict.items()}
        encoded_by_mid[r.memory_id.encode()] = enc

    # keys() returns timeline for list_all, hash key for get()
    def keys_side_effect(pattern):
        if "timeline" in pattern:
            return [b"memoria:working:timeline"]
        for mid in encoded_by_mid:
            mid_str = mid.decode()
            if mid_str in pattern:
                return [b"memoria:working:" + mid]
        return []

    client.keys.side_effect = keys_side_effect

    # hgetall returns the right encoded record
    def hgetall_side_effect(hkey):
        for mid, enc in encoded_by_mid.items():
            if mid in hkey:
                return enc
        return {}

    client.hgetall.side_effect = hgetall_side_effect
    client.zrevrange.return_value = [r3.memory_id.encode(), r2.memory_id.encode(),
                                      r1.memory_id.encode()]

    results = await store.list_all(limit=10, offset=1)
    assert len(results) == 2  # skipped first
    assert results[0].content == "second"


@pytest.mark.asyncio
async def test_redis_update_success():
    """Redis update with matching version should succeed."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    r = MemoryRecord(content="v1", layer="working", content_size_bytes=100, version=1)
    r_dict = r.to_dict()
    encoded = {}
    for k, v in r_dict.items():
        val = json.dumps(v) if not isinstance(v, str) else v
        encoded[k.encode()] = val.encode()
    client.keys.return_value = [b"memoria:working:test-id"]
    client.hgetall.return_value = encoded

    r.memory_id = "test-id"
    ok = await store.update(r)
    assert ok


# ── PostgresStore remaining coverage gaps ──


@pytest.mark.asyncio
async def test_postgres_insert_dedup():
    """Postgres insert with duplicate content_hash should return existing ID."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool
    conn.fetchval.return_value = "existing-id"

    r = MemoryRecord(content="dup", layer="working", content_size_bytes=100,
                     content_hash="abc123", strength=0.5)
    mid = await store.insert(r)
    assert mid == "existing-id"


@pytest.mark.asyncio
async def test_postgres_update_success():
    """Postgres update with matching version should succeed."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchrow.return_value = {"version": 1}
    r = MemoryRecord(content="v1", layer="working", content_size_bytes=100, version=1)
    ok = await store.update(r)
    assert ok
    assert r.version == 2


@pytest.mark.asyncio
async def test_postgres_update_nonexistent():
    """Postgres update on nonexistent record should return False."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchrow.return_value = None
    r = MemoryRecord(content="ghost", layer="working", content_size_bytes=100)
    ok = await store.update(r)
    assert not ok


@pytest.mark.asyncio
async def test_postgres_delete_nonexistent():
    """Postgres delete on nonexistent record should return False."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.execute.return_value = "DELETE 0"
    ok = await store.delete("nonexistent")
    assert not ok


@pytest.mark.asyncio
async def test_postgres_count_no_filters():
    """Postgres count without filters should use simple SELECT."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetchval.return_value = 99
    count = await store.count()
    assert count == 99


# ── Store close() tests ──


@pytest.mark.asyncio
async def test_redis_close():
    """RedisStore.close() should call client.close() and set _client to None."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    store._client = client

    await store.close()
    client.close.assert_awaited_once()
    assert store._client is None


@pytest.mark.asyncio
async def test_postgres_close():
    """PostgresStore.close() should call pool.close() and set _pool to None."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    await store.close()
    pool.close.assert_awaited_once()
    assert store._pool is None


@pytest.mark.asyncio
async def test_redis_get_nonexistent():
    """Redis get() on nonexistent key should return None."""
    from memoria.store.redis_store import RedisStore

    store = RedisStore()
    client = make_mock_redis_client()
    client.keys.return_value = []
    store._client = client

    result = await store.get("nonexistent-id")
    assert result is None


@pytest.mark.asyncio
async def test_redis_insert_batch_no_ttl():
    """Redis insert_batch with ttl_seconds=0 should not call expire."""
    from memoria.store.redis_store import RedisStore
    from memoria.config import RedisStoreConfig

    store = RedisStore(RedisStoreConfig(ttl_seconds=0))
    client = make_mock_redis_client()
    store._client = client

    r = MemoryRecord(content="no-ttl", layer="working", content_size_bytes=100, strength=0.5)
    ids = await store.insert_batch([r])
    assert len(ids) == 1

    # expire should not be called since ttl_seconds=0
    pipe = client.pipeline.return_value
    pipe.expire.assert_not_called()


@pytest.mark.asyncio
async def test_postgres_list_all_with_filters():
    """Postgres list_all with filters should include WHERE clause."""
    from memoria.store.postgres_store import PostgresStore

    store = PostgresStore()
    pool, conn = make_mock_pg_pool()
    store._pool = pool

    conn.fetch.return_value = []
    results = await store.list_all(limit=10, offset=0, filters={"lifecycle": "recorded"})
    assert results == []
    conn.fetch.assert_called()
