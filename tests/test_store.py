import asyncio

import pytest

from memoria.config import MySQLStoreConfig
from memoria.db_config import (
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_PORT,
    MYSQL_TEST_DATABASE,
    MYSQL_USER,
)
from memoria.record import MemoryRecord
from memoria.store.dict_store import DictStore
from memoria.store.mysql_store import MySQLStore
from memoria.utils.hashing import hash_content


def _make(content: str, **kw) -> MemoryRecord:
    r = MemoryRecord(content=content, **kw)
    r.content_hash = hash_content(content)
    r.content_size_bytes = len(content.encode("utf-8"))
    return r


# ── DictStore ──


@pytest.mark.asyncio
async def test_dict_insert_get():
    ds = DictStore()
    await ds.initialize()
    r = _make("hello")
    mid = await ds.insert(r)
    got = await ds.get(mid)
    assert got is not None
    assert got.content == "hello"
    await ds.close()


@pytest.mark.asyncio
async def test_dict_overflow():
    ds = DictStore()
    ds.config.max_items = 3
    await ds.initialize()
    for i in range(5):
        r = _make(f"item {i}", strength=0.1 + i * 0.1)
        await ds.insert(r)
    assert await ds.count() == 3
    await ds.close()


@pytest.mark.asyncio
async def test_dict_delete():
    ds = DictStore()
    await ds.initialize()
    r = _make("del me")
    mid = await ds.insert(r)
    assert await ds.delete(mid)
    assert await ds.get(mid) is None
    await ds.close()


@pytest.mark.asyncio
async def test_dict_list_all():
    ds = DictStore()
    await ds.initialize()
    await ds.insert(_make("a"))
    await ds.insert(_make("b"))
    results = await ds.list_all(limit=10)
    assert len(results) == 2
    await ds.close()


@pytest.mark.asyncio
async def test_dict_insert_batch():
    ds = DictStore()
    await ds.initialize()
    r1 = _make("batch1")
    r2 = _make("batch2")
    r3 = _make("batch3")
    ids = await ds.insert_batch([r1, r2, r3])
    assert len(ids) == 3
    assert await ds.count() == 3
    await ds.close()


@pytest.mark.asyncio
async def test_dict_get_batch():
    ds = DictStore()
    await ds.initialize()
    r1 = _make("g1")
    r2 = _make("g2")
    mid1 = await ds.insert(r1)
    mid2 = await ds.insert(r2)
    results = await ds.get_batch([mid1, mid2])
    assert len(results) == 2
    contents = {r.content for r in results}
    assert contents == {"g1", "g2"}
    await ds.close()


@pytest.mark.asyncio
async def test_dict_get_batch_unknown():
    ds = DictStore()
    await ds.initialize()
    results = await ds.get_batch(["nonexistent"])
    assert results == []
    await ds.close()


@pytest.mark.asyncio
async def test_dict_delete_batch():
    ds = DictStore()
    await ds.initialize()
    r1 = _make("d1")
    r2 = _make("d2")
    mid1 = await ds.insert(r1)
    mid2 = await ds.insert(r2)
    count = await ds.delete_batch([mid1, mid2])
    assert count == 2
    assert await ds.count() == 0
    await ds.close()


@pytest.mark.asyncio
async def test_dict_update_direct():
    """DictStore.update() with matching version should update record."""
    ds = DictStore()
    await ds.initialize()
    r = _make("before", version=1)
    mid = await ds.insert(r)
    fetched = await ds.get(mid)
    fetched.content = "after"
    ok = await ds.update(fetched)
    assert ok
    updated = await ds.get(mid)
    assert updated.content == "after"
    assert updated.version == 2
    await ds.close()


@pytest.mark.asyncio
async def test_dict_update_version_mismatch():
    """DictStore.update() with wrong version should return False."""
    ds = DictStore()
    await ds.initialize()
    r = _make("v1", version=1)
    mid = await ds.insert(r)
    fetched = await ds.get(mid)
    # Create a second copy with stale version (before the real update)
    stale = MemoryRecord.from_dict(fetched.to_dict())
    fetched.content = "after"
    await ds.update(fetched)  # version → 2
    # Now try to update with stale version=1
    ok = await ds.update(stale)
    assert not ok
    await ds.close()


@pytest.mark.asyncio
async def test_dict_update_nonexistent():
    """DictStore.update() on nonexistent record should return False."""
    ds = DictStore()
    await ds.initialize()
    r = _make("ghost")
    ok = await ds.update(r)
    assert not ok
    await ds.close()


@pytest.mark.asyncio
async def test_dict_get_nonexistent():
    """DictStore.get() on nonexistent key should return None."""
    ds = DictStore()
    await ds.initialize()
    result = await ds.get("nonexistent")
    assert result is None
    await ds.close()


@pytest.mark.asyncio
async def test_dict_delete_nonexistent():
    """DictStore.delete() on nonexistent key should return False."""
    ds = DictStore()
    await ds.initialize()
    ok = await ds.delete("nonexistent")
    assert not ok
    await ds.close()


# ── MySQLStore ──


def _mysql_config(prefix: str = "") -> MySQLStoreConfig:
    return MySQLStoreConfig(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        database=MYSQL_TEST_DATABASE,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        table_prefix=prefix,
        pool_min_size=1,
        pool_max_size=3,
    )


@pytest.fixture
async def mysql_store():
    """创建带隔离前缀的 MySQLStore，测试结束后清理数据。"""
    cfg = _mysql_config(prefix="t_")
    store = MySQLStore(cfg)
    await store.initialize()
    prefix_full = f"{cfg.table_prefix}memories"
    async with store._pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(f"DELETE FROM {prefix_full}")
            await conn.commit()
    yield store
    await store.close()


@pytest.mark.asyncio
async def test_mysql_insert_get(mysql_store):
    r = _make("mysql test")
    mid = await mysql_store.insert(r)
    got = await mysql_store.get(mid)
    assert got is not None
    assert got.content == "mysql test"


@pytest.mark.asyncio
async def test_mysql_content_hash_idempotent(mysql_store):
    r1 = _make("same content")
    r2 = _make("same content")
    mid1 = await mysql_store.insert(r1)
    mid2 = await mysql_store.insert(r2)
    assert mid1 == mid2


@pytest.mark.asyncio
async def test_mysql_list_all_pagination(mysql_store):
    for i in range(5):
        await mysql_store.insert(_make(f"item {i}"))
    page = await mysql_store.list_all(limit=2, offset=0)
    assert len(page) == 2
    page2 = await mysql_store.list_all(limit=2, offset=2)
    assert len(page2) == 2


@pytest.mark.asyncio
async def test_mysql_filters(mysql_store):
    await mysql_store.insert(_make("a", session_id="s1"))
    await mysql_store.insert(_make("b", session_id="s2"))
    assert await mysql_store.count({"session_id": "s1"}) == 1
    assert await mysql_store.count({"session_id": "s3"}) == 0


@pytest.mark.asyncio
async def test_mysql_insert_batch(mysql_store):
    r1 = _make("batch1")
    r2 = _make("batch2")
    r3 = _make("batch3")
    ids = await mysql_store.insert_batch([r1, r2, r3])
    assert len(ids) == 3
    assert await mysql_store.count() == 3


@pytest.mark.asyncio
async def test_mysql_update_success(mysql_store):
    r = _make("before update")
    mid = await mysql_store.insert(r)
    fetched = await mysql_store.get(mid)
    fetched.content = "after update"
    ok = await mysql_store.update(fetched)
    assert ok
    updated = await mysql_store.get(mid)
    assert updated.content == "after update"
    assert updated.version == 2


@pytest.mark.asyncio
async def test_mysql_update_version_mismatch(mysql_store):
    r = _make("v1")
    mid = await mysql_store.insert(r)
    r2 = await mysql_store.get(mid)
    r2.version = 99  # Wrong version
    ok = await mysql_store.update(r2)
    assert not ok


@pytest.mark.asyncio
async def test_mysql_update_nonexistent(mysql_store):
    r = _make("ghost")
    ok = await mysql_store.update(r)
    assert not ok


@pytest.mark.asyncio
async def test_mysql_get_batch(mysql_store):
    r1 = _make("g1")
    r2 = _make("g2")
    mid1 = await mysql_store.insert(r1)
    mid2 = await mysql_store.insert(r2)
    results = await mysql_store.get_batch([mid1, mid2])
    assert len(results) == 2
    contents = {r.content for r in results}
    assert contents == {"g1", "g2"}


@pytest.mark.asyncio
async def test_mysql_get_batch_empty(mysql_store):
    results = await mysql_store.get_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_mysql_delete(mysql_store):
    r = _make("del me")
    mid = await mysql_store.insert(r)
    ok = await mysql_store.delete(mid)
    assert ok
    assert await mysql_store.get(mid) is None


@pytest.mark.asyncio
async def test_mysql_delete_nonexistent(mysql_store):
    ok = await mysql_store.delete("nonexistent-id")
    assert not ok


@pytest.mark.asyncio
async def test_mysql_delete_batch(mysql_store):
    r1 = _make("d1")
    r2 = _make("d2")
    mid1 = await mysql_store.insert(r1)
    mid2 = await mysql_store.insert(r2)
    count = await mysql_store.delete_batch([mid1, mid2])
    assert count == 2
    assert await mysql_store.count() == 0


@pytest.mark.asyncio
async def test_mysql_delete_batch_empty(mysql_store):
    count = await mysql_store.delete_batch([])
    assert count == 0


@pytest.mark.asyncio
async def test_mysql_size_bytes(mysql_store):
    r1 = _make("hello world")  # 11 bytes
    r2 = _make("hi")           # 2 bytes
    await mysql_store.insert(r1)
    await mysql_store.insert(r2)
    size = await mysql_store.size_bytes()
    assert size == 13


@pytest.mark.asyncio
async def test_mysql_list_all_with_filters(mysql_store):
    await mysql_store.insert(_make("a", lifecycle="recorded"))
    await mysql_store.insert(_make("b", lifecycle="forgotten"))
    await mysql_store.insert(_make("c", lifecycle="recorded"))
    results = await mysql_store.list_all(filters={"lifecycle": "recorded"})
    assert len(results) == 2
    assert all(r.lifecycle == "recorded" for r in results)


@pytest.mark.asyncio
async def test_mysql_close(mysql_store):
    # close() is called by the fixture, but test that it's idempotent
    store = MySQLStore(_mysql_config(prefix="t2_"))
    await store.initialize()
    await store.close()
    assert store._pool is None  # pool should be cleaned up
    await store.close()  # Should not raise
