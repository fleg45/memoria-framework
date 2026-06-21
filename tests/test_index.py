import pytest

from memoria.index.keyword_index import KeywordIndex
from memoria.index.temporal_index import TemporalIndex
from memoria.record import MemoryRecord
from datetime import datetime, timezone, timedelta


@pytest.mark.asyncio
async def test_keyword_index_search():
    ki = KeywordIndex()
    r1 = MemoryRecord(content="Python is a programming language", types=["semantic"])
    r2 = MemoryRecord(content="JavaScript for frontend development", types=["semantic"])
    await ki.index(r1)
    await ki.index(r2)

    results = await ki.search("Python programming", limit=5)
    assert len(results) >= 1
    assert r1.memory_id in [mid for mid, _ in results]


@pytest.mark.asyncio
async def test_keyword_chinese():
    ki = KeywordIndex()
    r = MemoryRecord(content="Python 是一种编程语言", types=["semantic"])
    await ki.index(r)

    results = await ki.search("Python 编程", limit=5)
    assert len(results) >= 1


@pytest.mark.asyncio
async def test_keyword_deindex():
    ki = KeywordIndex()
    r = MemoryRecord(content="unique term xyzabc")
    await ki.index(r)

    results = await ki.search("xyzabc", limit=5)
    assert len(results) == 1

    await ki.deindex(r.memory_id)
    results = await ki.search("xyzabc", limit=5)
    assert len(results) == 0


@pytest.mark.asyncio
async def test_temporal_index_range():
    ti = TemporalIndex()
    now = datetime.now(timezone.utc)

    r1 = MemoryRecord(content="old", event_time=now - timedelta(days=10))
    r2 = MemoryRecord(content="recent", event_time=now - timedelta(hours=1))
    r3 = MemoryRecord(content="now", event_time=now)
    await ti.index(r1)
    await ti.index(r2)
    await ti.index(r3)

    week = now - timedelta(days=7)
    results = await ti.search(query=(week, now), limit=5)
    assert len(results) >= 2
    # r1 should not be in results (older than a week)
    found_ids = {mid for mid, _ in results}
    assert r1.memory_id not in found_ids


@pytest.mark.asyncio
async def test_temporal_index_recency():
    ti = TemporalIndex()
    now = datetime.now(timezone.utc)

    r1 = MemoryRecord(content="older", event_time=now - timedelta(days=5))
    r2 = MemoryRecord(content="newer", event_time=now)
    await ti.index(r1)
    await ti.index(r2)

    results = await ti.search(limit=5)
    assert len(results) >= 2
    assert results[0][0] == r2.memory_id, "Newer memory should rank first"


# ── KeywordIndex clear ──


@pytest.mark.asyncio
async def test_keyword_index_clear():
    """clear() should remove all indexed documents."""
    from memoria.index.keyword_index import KeywordIndex
    from memoria.record import MemoryRecord

    ki = KeywordIndex()
    r = MemoryRecord(content="test clear", layer="working", content_size_bytes=100)
    await ki.index(r)
    assert len(await ki.search("test")) > 0

    await ki.clear()
    assert await ki.search("test") == []


@pytest.mark.asyncio
async def test_keyword_index_search_offset():
    """search() with offset should skip first N results."""
    from memoria.index.keyword_index import KeywordIndex
    from memoria.record import MemoryRecord

    ki = KeywordIndex()
    r1 = MemoryRecord(content="common keyword one", layer="working", content_size_bytes=100)
    r2 = MemoryRecord(content="common keyword two", layer="working", content_size_bytes=100)
    r3 = MemoryRecord(content="common keyword three", layer="working", content_size_bytes=100)
    await ki.index(r1)
    await ki.index(r2)
    await ki.index(r3)

    all_results = await ki.search("common")
    assert len(all_results) == 3
    offset_results = await ki.search("common", offset=1)
    assert len(offset_results) == 2


# ── KeywordIndex search with filters ──


@pytest.mark.asyncio
async def test_keyword_index_search_with_filters():
    """search() with filters should only return matching records."""
    ki = KeywordIndex()
    r1 = MemoryRecord(content="alpha beta", layer="working", lifecycle="recorded", content_size_bytes=100)
    r2 = MemoryRecord(content="alpha gamma", layer="short_term", lifecycle="recorded", content_size_bytes=100)
    r3 = MemoryRecord(content="beta delta", layer="working", lifecycle="forgotten", content_size_bytes=100)
    await ki.index(r1)
    await ki.index(r2)
    await ki.index(r3)

    # Filter by layer
    results = await ki.search("alpha", filters={"layer": "working"})
    ids = {mid for mid, _ in results}
    assert r1.memory_id in ids
    assert r2.memory_id not in ids  # short_term

    # Filter by lifecycle
    results = await ki.search("beta", filters={"lifecycle": "forgotten"})
    ids = {mid for mid, _ in results}
    assert r3.memory_id in ids
    assert r1.memory_id not in ids  # recorded

    # Filter with list value (lifecycle in [...])
    results = await ki.search("alpha", filters={"lifecycle": ["recorded", "forgotten"]})
    ids = {mid for mid, _ in results}
    assert r1.memory_id in ids
    assert r3.memory_id not in ids  # r3 doesn't match "alpha"


# ── TemporalIndex filters / offset / datetime ──


@pytest.mark.asyncio
async def test_temporal_index_search_with_filters():
    """search() with filters should only return matching records."""
    ti = TemporalIndex()
    r1 = MemoryRecord(content="t1", layer="working", lifecycle="recorded", content_size_bytes=100)
    r2 = MemoryRecord(content="t2", layer="short_term", lifecycle="recorded", content_size_bytes=100)
    await ti.index(r1)
    await ti.index(r2)

    results = await ti.search(filters={"layer": "working"})
    ids = {mid for mid, _ in results}
    assert r1.memory_id in ids
    assert r2.memory_id not in ids


@pytest.mark.asyncio
async def test_temporal_index_search_with_offset():
    """search() with offset should skip first N results."""
    ti = TemporalIndex()
    for i in range(3):
        r = MemoryRecord(content=f"t{i}", content_size_bytes=100)
        await ti.index(r)

    all_results = await ti.search()
    assert len(all_results) == 3
    offset_results = await ti.search(offset=1)
    assert len(offset_results) == 2


@pytest.mark.asyncio
async def test_temporal_index_search_with_datetime():
    """search() with a bare datetime should return all results sorted by recency."""
    ti = TemporalIndex()
    now = datetime.now(timezone.utc)
    r1 = MemoryRecord(content="older", event_time=now - timedelta(days=10), content_size_bytes=100)
    r2 = MemoryRecord(content="newer", event_time=now, content_size_bytes=100)
    await ti.index(r1)
    await ti.index(r2)

    results = await ti.search(query=now)
    assert len(results) == 2
    # Newer should rank first
    assert results[0][0] == r2.memory_id


# ── TemporalIndex clear / deindex ──


@pytest.mark.asyncio
async def test_temporal_index_clear():
    """clear() should remove all indexed entries."""
    from memoria.index.temporal_index import TemporalIndex
    from memoria.record import MemoryRecord

    ti = TemporalIndex()
    r = MemoryRecord(content="t1", layer="working", content_size_bytes=100)
    await ti.index(r)
    assert len(await ti.search()) > 0

    await ti.clear()
    assert await ti.search() == []


@pytest.mark.asyncio
async def test_temporal_index_deindex():
    """deindex() should remove a specific memory from the index."""
    from memoria.index.temporal_index import TemporalIndex
    from memoria.record import MemoryRecord

    ti = TemporalIndex()
    r1 = MemoryRecord(content="td1", layer="working", content_size_bytes=100)
    r2 = MemoryRecord(content="td2", layer="working", content_size_bytes=100)
    await ti.index(r1)
    await ti.index(r2)
    assert len(await ti.search()) == 2

    await ti.deindex(r1.memory_id)
    results = await ti.search()
    assert len(results) == 1
    assert results[0][0] == r2.memory_id
