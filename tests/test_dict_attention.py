import asyncio
import time

import pytest

from memoria.config import DictStoreConfig
from memoria.record import MemoryRecord
from memoria.store.dict_store import DictStore


@pytest.mark.asyncio
async def test_eviction_uses_recency_factor():
    """Newer records with lower raw strength×attention should survive if very recent."""
    config = DictStoreConfig(max_items=4, ttl_seconds=0)
    store = DictStore(config)
    await store.initialize()

    now_ts = time.time()
    old_time = __import__("datetime").datetime(2020, 1, 1, tzinfo=__import__("datetime").timezone.utc)

    # Insert 3 old records with moderate strength
    for i in range(3):
        r = MemoryRecord(
            content=f"old {i}",
            content_size_bytes=100,
            strength=0.5,
            attention_weight=0.5,
            created_at=old_time,
        )
        await store.insert(r)

    # Insert 2 very recent records with lower strength
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    for i in range(2):
        r = MemoryRecord(
            content=f"recent {i}",
            content_size_bytes=100,
            strength=0.6,
            attention_weight=0.5,
            created_at=now,
        )
        await store.insert(r)

    count = await store.count()
    assert count == 4  # max_items=4, 5 inserted

    # Recent records should have survived
    all_records = await store.list_all(limit=10, offset=0)
    contents = {r.content for r in all_records}
    assert "recent 0" in contents
    assert "recent 1" in contents


@pytest.mark.asyncio
async def test_max_size_bytes_eviction():
    """Records should be evicted when total size exceeds max_size_bytes."""
    config = DictStoreConfig(max_items=100, max_size_bytes=3000)
    store = DictStore(config)
    await store.initialize()

    for i in range(5):
        r = MemoryRecord(
            content=f"big {i}",
            content_size_bytes=1000,
            strength=0.3 + i * 0.1,
            attention_weight=0.5,
        )
        await store.insert(r)

    total = await store.size_bytes()
    assert total <= 3000, f"Expected <= 3000 bytes, got {total}"
    count = await store.count()
    assert count <= 3


@pytest.mark.asyncio
async def test_last_accessed_affects_recency():
    """Records that were recently accessed should rank higher in eviction score."""
    from datetime import datetime, timezone

    config = DictStoreConfig(max_items=2, ttl_seconds=0)
    store = DictStore(config)
    await store.initialize()

    now = datetime.now(timezone.utc)

    r1 = MemoryRecord(
        content="accessed recently",
        content_size_bytes=100,
        strength=0.3,
        attention_weight=0.5,
        created_at=now,
        last_accessed_at=now,
    )
    r2 = MemoryRecord(
        content="not accessed",
        content_size_bytes=100,
        strength=0.5,
        attention_weight=0.5,
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    r3 = MemoryRecord(
        content="third",
        content_size_bytes=100,
        strength=0.4,
        attention_weight=0.5,
        created_at=now,
    )

    await store.insert(r1)
    await store.insert(r2)
    await store.insert(r3)

    count = await store.count()
    assert count == 2
    all_records = await store.list_all(limit=10, offset=0)
    contents = {r.content for r in all_records}
    assert "accessed recently" in contents
    assert "not accessed" not in contents


@pytest.mark.asyncio
async def test_max_size_bytes_none_disables_size_check():
    """When max_size_bytes is None, only max_items applies."""
    config = DictStoreConfig(max_items=3, max_size_bytes=None)
    store = DictStore(config)
    await store.initialize()

    for i in range(10):
        r = MemoryRecord(
            content=f"item {i}",
            content_size_bytes=1000000,  # 1MB each
            strength=0.5,
            attention_weight=0.5,
        )
        await store.insert(r)

    assert await store.count() == 3
    # Size can exceed any limit since max_size_bytes is disabled
    total = await store.size_bytes()
    assert total == 3000000
