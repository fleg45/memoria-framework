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
