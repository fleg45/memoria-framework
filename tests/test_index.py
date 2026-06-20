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
