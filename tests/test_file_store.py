import pytest
import tempfile
import os

from memoria.config import FileStoreConfig
from memoria.record import MemoryRecord
from memoria.store.file_store import FileStore


@pytest.fixture
async def file_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = FileStoreConfig(base_dir=tmpdir)
        store = FileStore(config)
        await store.initialize()
        yield store
        await store.close()


@pytest.mark.asyncio
async def test_insert_and_get(file_store):
    r = MemoryRecord(content="archived doc", content_size_bytes=100, lifecycle="archived")
    mid = await file_store.insert(r)
    got = await file_store.get(mid)
    assert got is not None
    assert got.content == "archived doc"
    assert mid == r.memory_id


@pytest.mark.asyncio
async def test_batch_insert(file_store):
    records = [
        MemoryRecord(content=f"batch {i}", content_size_bytes=10, lifecycle="archived")
        for i in range(5)
    ]
    ids = await file_store.insert_batch(records)
    assert len(ids) == 5
    assert await file_store.count() == 5


@pytest.mark.asyncio
async def test_list_all_pagination(file_store):
    for i in range(10):
        r = MemoryRecord(content=f"item {i}", content_size_bytes=10, lifecycle="archived")
        await file_store.insert(r)
    results = await file_store.list_all(limit=3, offset=0)
    assert len(results) == 3
    results2 = await file_store.list_all(limit=3, offset=3)
    assert len(results2) == 3
    results3 = await file_store.list_all(limit=3, offset=9)
    assert len(results3) == 1


@pytest.mark.asyncio
async def test_delete(file_store):
    r = MemoryRecord(content="to delete", content_size_bytes=50, lifecycle="archived")
    mid = await file_store.insert(r)
    assert await file_store.delete(mid)
    assert await file_store.get(mid) is None
    assert await file_store.count() == 0


@pytest.mark.asyncio
async def test_get_nonexistent(file_store):
    assert await file_store.get("nonexistent-id") is None


@pytest.mark.asyncio
async def test_update_optimistic_lock(file_store):
    r = MemoryRecord(content="v1", content_size_bytes=10, version=1, lifecycle="archived")
    mid = await file_store.insert(r)
    r2 = MemoryRecord(content="v2", content_size_bytes=10, lifecycle="archived")
    r2.memory_id = mid
    r2.version = 1
    ok = await file_store.update(r2)
    assert ok
    got = await file_store.get(mid)
    assert got is not None
    assert got.content == "v2"
    assert got.version == 2


@pytest.mark.asyncio
async def test_count_filters(file_store):
    r1 = MemoryRecord(content="a", lifecycle="archived", session_id="s1", content_size_bytes=10)
    r2 = MemoryRecord(content="b", lifecycle="archived", session_id="s2", content_size_bytes=10)
    await file_store.insert(r1)
    await file_store.insert(r2)
    assert await file_store.count({"session_id": "s1"}) == 1
    assert await file_store.count({"session_id": "s3"}) == 0


@pytest.mark.asyncio
async def test_size_bytes(file_store):
    r = MemoryRecord(content="test", content_size_bytes=42, lifecycle="archived")
    await file_store.insert(r)
    size = await file_store.size_bytes()
    assert size == 42


# ── FileStore batch operations ──


@pytest.mark.asyncio
async def test_file_store_get_batch(file_store):
    r1 = MemoryRecord(content="gb1", content_size_bytes=100)
    r2 = MemoryRecord(content="gb2", content_size_bytes=200)
    mid1 = await file_store.insert(r1)
    mid2 = await file_store.insert(r2)
    results = await file_store.get_batch([mid1, mid2])
    assert len(results) == 2
    contents = {r.content for r in results}
    assert contents == {"gb1", "gb2"}


@pytest.mark.asyncio
async def test_file_store_get_batch_empty(file_store):
    results = await file_store.get_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_file_store_delete_batch(file_store):
    r1 = MemoryRecord(content="db1", content_size_bytes=100)
    r2 = MemoryRecord(content="db2", content_size_bytes=200)
    mid1 = await file_store.insert(r1)
    mid2 = await file_store.insert(r2)
    count = await file_store.delete_batch([mid1, mid2])
    assert count == 2
    assert await file_store.count() == 0


@pytest.mark.asyncio
async def test_file_store_delete_batch_empty(file_store):
    count = await file_store.delete_batch([])
    assert count == 0


# ── FileStore filters & dedup ──


@pytest.mark.asyncio
async def test_file_store_list_all_with_filters(file_store):
    r1 = MemoryRecord(content="fa", layer="working", lifecycle="recorded", content_size_bytes=100)
    r2 = MemoryRecord(content="fb", layer="working", lifecycle="forgotten", content_size_bytes=100)
    r3 = MemoryRecord(content="fc", layer="archive", lifecycle="recorded", content_size_bytes=100)
    await file_store.insert(r1)
    await file_store.insert(r2)
    await file_store.insert(r3)

    results = await file_store.list_all(filters={"lifecycle": "recorded"})
    assert len(results) == 2
    assert all(r.lifecycle == "recorded" for r in results)


@pytest.mark.asyncio
async def test_file_store_content_hash_dedup(file_store):
    from memoria.utils.hashing import hash_content
    content = "dedup test content"
    h = hash_content(content)
    r1 = MemoryRecord(content=content, content_hash=h, content_size_bytes=len(content.encode()))
    r2 = MemoryRecord(content=content, content_hash=h, content_size_bytes=len(content.encode()))
    mid1 = await file_store.insert(r1)
    mid2 = await file_store.insert(r2)
    assert mid1 == mid2  # Same hash → same memory_id
    assert await file_store.count() == 1
