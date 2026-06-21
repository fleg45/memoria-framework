import asyncio

import pytest

from memoria.config import SensoryStoreConfig
from memoria.record import MemoryRecord
from memoria.store.sensory_store import SensoryMemoryStore


@pytest.fixture
async def sensory_store():
    store = SensoryMemoryStore(SensoryStoreConfig(capacity=5))
    await store.initialize()
    yield store
    await store.close()


@pytest.mark.asyncio
async def test_insert_and_get(sensory_store):
    r = MemoryRecord(content="raw observation", content_size_bytes=100)
    mid = await sensory_store.insert(r)
    got = await sensory_store.get(mid)
    assert got is not None
    assert got.content == "raw observation"


@pytest.mark.asyncio
async def test_capacity_eviction(sensory_store):
    for i in range(7):
        r = MemoryRecord(content=f"obs {i}", content_size_bytes=10, strength=0.5)
        await sensory_store.insert(r)
    count = await sensory_store.count()
    assert count <= 5


@pytest.mark.asyncio
async def test_flush_returns_all_and_clears(sensory_store):
    for i in range(3):
        r = MemoryRecord(content=f"flush {i}", content_size_bytes=10)
        await sensory_store.insert(r)
    flushed = await sensory_store.flush()
    assert len(flushed) == 3
    assert await sensory_store.count() == 0


@pytest.mark.asyncio
async def test_on_discard_callback():
    discarded = []

    async def on_discard(record):
        discarded.append(record.memory_id)

    store = SensoryMemoryStore(SensoryStoreConfig(capacity=3))
    store.on_discard = on_discard
    await store.initialize()

    for i in range(6):
        r = MemoryRecord(content=f"cb {i}", content_size_bytes=10, strength=0.5)
        await store.insert(r)

    assert len(discarded) >= 3
    await store.close()


@pytest.mark.asyncio
async def test_batch_insert(sensory_store):
    records = [
        MemoryRecord(content=f"batch {i}", content_size_bytes=10) for i in range(3)
    ]
    ids = await sensory_store.insert_batch(records)
    assert len(ids) == 3
    assert await sensory_store.count() == 3


@pytest.mark.asyncio
async def test_delete_and_count(sensory_store):
    r = MemoryRecord(content="to delete", content_size_bytes=50)
    mid = await sensory_store.insert(r)
    assert await sensory_store.count() == 1
    assert await sensory_store.delete(mid)
    assert await sensory_store.count() == 0
    assert await sensory_store.get(mid) is None


@pytest.mark.asyncio
async def test_update_not_supported_l0(sensory_store):
    """L0 sensory store is append-only — update returns False."""
    r = MemoryRecord(content="v1", content_size_bytes=10, version=1)
    mid = await sensory_store.insert(r)
    r2 = MemoryRecord(content="v2", content_size_bytes=10)
    r2.memory_id = mid
    r2.version = 1
    ok = await sensory_store.update(r2)
    assert not ok  # L0 is append-only


@pytest.mark.asyncio
async def test_list_all_pagination(sensory_store):
    for i in range(5):
        r = MemoryRecord(content=f"page {i}", content_size_bytes=10)
        await sensory_store.insert(r)
    page1 = await sensory_store.list_all(limit=2, offset=0)
    page2 = await sensory_store.list_all(limit=2, offset=2)
    page3 = await sensory_store.list_all(limit=2, offset=4)
    assert len(page1) == 2
    assert len(page2) == 2
    assert len(page3) == 1


@pytest.mark.asyncio
async def test_size_bytes(sensory_store):
    r = MemoryRecord(content="hello", content_size_bytes=50)
    await sensory_store.insert(r)
    size = await sensory_store.size_bytes()
    assert size == 50


# ── SensoryStore batch operations ──


@pytest.mark.asyncio
async def test_sensory_get_batch(sensory_store):
    r1 = MemoryRecord(content="sb1", content_size_bytes=10)
    r2 = MemoryRecord(content="sb2", content_size_bytes=20)
    mid1 = await sensory_store.insert(r1)
    mid2 = await sensory_store.insert(r2)
    results = await sensory_store.get_batch([mid1, mid2])
    assert len(results) == 2
    contents = {r.content for r in results}
    assert contents == {"sb1", "sb2"}


@pytest.mark.asyncio
async def test_sensory_get_batch_empty(sensory_store):
    results = await sensory_store.get_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_sensory_delete_batch(sensory_store):
    r1 = MemoryRecord(content="sd1", content_size_bytes=10)
    r2 = MemoryRecord(content="sd2", content_size_bytes=20)
    mid1 = await sensory_store.insert(r1)
    mid2 = await sensory_store.insert(r2)
    count = await sensory_store.delete_batch([mid1, mid2])
    assert count == 2
    assert await sensory_store.count() == 0


@pytest.mark.asyncio
async def test_sensory_delete_batch_empty(sensory_store):
    count = await sensory_store.delete_batch([])
    assert count == 0


# ── SensoryStore TTL expiration ──


@pytest.mark.asyncio
async def test_sensory_ttl_expiration():
    """Records past TTL should be evicted during get/count/list_all."""
    from datetime import datetime, timezone, timedelta
    store = SensoryMemoryStore(SensoryStoreConfig(capacity=10, ttl_seconds=1))
    await store.initialize()

    old = datetime.now(timezone.utc) - timedelta(hours=1)
    r_old = MemoryRecord(content="expired", created_at=old, content_size_bytes=10)
    r_new = MemoryRecord(content="fresh", content_size_bytes=10)
    await store.insert(r_old)
    await store.insert(r_new)

    # After insertion, expired should be evicted on next operation
    count = await store.count()
    assert count >= 1  # At least fresh record remains
    assert await store.get(r_old.memory_id) is None  # Expired should be gone
    await store.close()


# ── SensoryStore filters ──


@pytest.mark.asyncio
async def test_sensory_count_with_filters(sensory_store):
    r1 = MemoryRecord(content="sfa", lifecycle="recorded", content_size_bytes=10)
    r2 = MemoryRecord(content="sfb", lifecycle="forgotten", content_size_bytes=10)
    await sensory_store.insert(r1)
    await sensory_store.insert(r2)
    assert await sensory_store.count({"lifecycle": "recorded"}) == 1
    assert await sensory_store.count({"lifecycle": "forgotten"}) == 1
    assert await sensory_store.count({"lifecycle": "purged"}) == 0


@pytest.mark.asyncio
async def test_sensory_list_all_with_filters(sensory_store):
    r1 = MemoryRecord(content="la1", layer="sensory", content_size_bytes=10)
    r2 = MemoryRecord(content="la2", layer="sensory", lifecycle="archived", content_size_bytes=10)
    await sensory_store.insert(r1)
    await sensory_store.insert(r2)

    results = await sensory_store.list_all(filters={"lifecycle": "recorded"})
    assert len(results) == 1
    assert results[0].content == "la1"
