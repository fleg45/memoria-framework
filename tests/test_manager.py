import asyncio

import aiomysql
import pytest

from memoria import MemoriaConfig, MemoriaManager
from memoria.config import DictStoreConfig, MySQLStoreConfig
from memoria.db_config import (
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_PORT,
    MYSQL_TEST_DATABASE,
    MYSQL_USER,
)


@pytest.fixture(autouse=True)
async def _clean_mysql():
    """每个测试前清理 MySQL 测试表，确保测试隔离。"""
    pool = await aiomysql.create_pool(
        host=MYSQL_HOST, port=MYSQL_PORT, db=MYSQL_TEST_DATABASE,
        user=MYSQL_USER, password=MYSQL_PASSWORD, minsize=1, maxsize=3,
        charset="utf8mb4", autocommit=True,
    )
    try:
        async with pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM lt_memories")
    except Exception:
        pass
    pool.close()
    await pool.wait_closed()


@pytest.fixture
def config():
    return MemoriaConfig(
        stores={
            "working": DictStoreConfig(max_items=50, ttl_seconds=3600),
            "long_term": MySQLStoreConfig(
                database=MYSQL_TEST_DATABASE, table_prefix="lt_",
                pool_min_size=1, pool_max_size=3,
            ),
        },
        indexes={
            "working": ["keyword", "temporal"],
            "long_term": ["keyword", "temporal"],
        },
    )


@pytest.mark.asyncio
async def test_store_and_recall(config):
    mgr = MemoriaManager(config)
    mid = await mgr.store("用户叫张三", layer="long_term", types=["semantic", "social"], importance=0.8)
    await mgr.store("张三喜欢短回复", layer="long_term", types=["semantic", "social"], importance=0.7)

    results = await mgr.recall("张三", layers=["long_term"], limit=5)
    assert len(results) == 2
    assert all("张三" in str(r.content) for r in results)
    await mgr.close()


@pytest.mark.asyncio
async def test_direct_id_lookup(config):
    mgr = MemoriaManager(config)
    mid = await mgr.store("hello world", layer="long_term")
    results = await mgr.recall(memory_id=mid)
    assert len(results) == 1
    assert results[0].content == "hello world"
    await mgr.close()


@pytest.mark.asyncio
async def test_forget_and_remember(config):
    mgr = MemoriaManager(config)
    mid = await mgr.store("secret", layer="long_term", types=["semantic"])

    await mgr.forget(mid)
    results = await mgr.recall("secret", layers=["long_term"], limit=5)
    assert len(results) == 0

    await mgr.remember(mid)
    results = await mgr.recall("secret", layers=["long_term"], limit=5)
    assert len(results) == 1
    assert results[0].lifecycle == "recorded"
    await mgr.close()


@pytest.mark.asyncio
async def test_maintenance(config):
    from datetime import datetime, timedelta, timezone
    from memoria.record import MemoryRecord

    mgr = MemoriaManager(config)
    await mgr.initialize()

    old_time = datetime.now(timezone.utc) - timedelta(days=60)
    r = MemoryRecord(
        content="old enough to be forgotten",
        layer="long_term",
        types=["semantic"],
        importance=0.5,
        strength=0.5,
        created_at=old_time,
        half_life_hours=168,
    )
    store = mgr._stores["long_term"]
    mid = await store.insert(r)
    await mgr._index_record(r)

    result = await mgr.maintenance()
    assert result["forgotten"] >= 1, f"Expected at least 1 forgotten, got {result}"

    record = await store.get(mid)
    assert record.lifecycle == "forgotten", (
        f"Expected forgotten, got {record.lifecycle} (strength={record.strength:.4f})"
    )
    await mgr.close()


@pytest.mark.asyncio
async def test_stats(config):
    mgr = MemoriaManager(config)
    await mgr.store("a", layer="long_term")
    await mgr.store("b", layer="long_term")
    await mgr.store("c", layer="working")

    stats = await mgr.stats()
    assert "long_term" in stats
    assert "working" in stats
    assert stats["long_term"]["total"] == 2
    assert stats["working"]["total"] == 1
    await mgr.close()


@pytest.mark.asyncio
async def test_update(config):
    mgr = MemoriaManager(config)
    mid = await mgr.store("old content", layer="long_term")

    ok = await mgr.update(mid, content="new content", importance=0.9)
    assert ok

    results = await mgr.recall(memory_id=mid)
    assert results[0].content == "new content"
    assert results[0].importance == 0.9
    await mgr.close()
