import pytest
import numpy as np

from memoria.config import EmbeddingIndexConfig
from memoria.index.embedding_index import EmbeddingIndex
from memoria.record import MemoryRecord


@pytest.fixture
async def embedding_index():
    idx = EmbeddingIndex(EmbeddingIndexConfig(mode="numpy", dimension=4))
    await idx.initialize()
    yield idx
    await idx.clear()
    await idx.close()


@pytest.mark.asyncio
async def test_index_and_search_numpy(embedding_index):
    r1 = MemoryRecord(content="cat", embedding=[1.0, 0.0, 0.0, 0.0])
    r2 = MemoryRecord(content="dog", embedding=[0.0, 1.0, 0.0, 0.0])
    r3 = MemoryRecord(content="kitten", embedding=[0.9, 0.1, 0.0, 0.0])

    await embedding_index.index(r1)
    await embedding_index.index(r2)
    await embedding_index.index(r3)

    # Search with cat-like vector
    results = await embedding_index.search([1.0, 0.0, 0.0, 0.0], limit=3)
    assert len(results) == 3
    # "cat" should be closest (cosine ~1.0)
    assert results[0][0] == r1.memory_id
    # "kitten" should be second (cosine ~0.9 with normalization)
    assert results[1][0] == r3.memory_id
    # "dog" should be last (orthogonal)
    assert results[2][0] == r2.memory_id


@pytest.mark.asyncio
async def test_search_with_filters(embedding_index):
    r1 = MemoryRecord(content="cat", embedding=[1.0, 0.0, 0.0, 0.0], layer="working")
    r2 = MemoryRecord(content="dog", embedding=[0.0, 1.0, 0.0, 0.0], layer="archive")

    await embedding_index.index(r1)
    await embedding_index.index(r2)

    results = await embedding_index.search(
        [1.0, 0.0, 0.0, 0.0], filters={"layer": "working"}, limit=5
    )
    assert len(results) == 1
    assert results[0][0] == r1.memory_id


@pytest.mark.asyncio
async def test_deindex(embedding_index):
    r = MemoryRecord(content="target", embedding=[1.0, 2.0, 3.0, 4.0])
    await embedding_index.index(r)

    results = await embedding_index.search([1.0, 2.0, 3.0, 4.0], limit=5)
    assert len(results) == 1

    await embedding_index.deindex(r.memory_id)
    results = await embedding_index.search([1.0, 2.0, 3.0, 4.0], limit=5)
    assert len(results) == 0


@pytest.mark.asyncio
async def test_clear(embedding_index):
    r1 = MemoryRecord(content="a", embedding=[1.0, 0.0, 0.0, 0.0])
    r2 = MemoryRecord(content="b", embedding=[0.0, 1.0, 0.0, 0.0])
    await embedding_index.index(r1)
    await embedding_index.index(r2)

    await embedding_index.clear()
    results = await embedding_index.search([1.0, 0.0, 0.0, 0.0], limit=5)
    assert len(results) == 0


@pytest.mark.asyncio
async def test_search_with_list_query(embedding_index):
    r = MemoryRecord(content="test", embedding=[0.5, 0.5, 0.5, 0.5])
    await embedding_index.index(r)

    results = await embedding_index.search([0.5, 0.5, 0.5, 0.5], limit=5)
    assert len(results) == 1


@pytest.mark.asyncio
async def test_search_memoryrecord_query(embedding_index):
    r = MemoryRecord(content="test", embedding=[0.1, 0.2, 0.3, 0.4])
    await embedding_index.index(r)

    query_record = MemoryRecord(content="query", embedding=[0.1, 0.2, 0.3, 0.4])
    results = await embedding_index.search(query_record, limit=5)
    assert len(results) == 1


@pytest.mark.asyncio
async def test_index_updates_existing(embedding_index):
    """Indexing the same memory_id twice should replace the old embedding."""
    r1 = MemoryRecord(memory_id="same-id", content="v1", embedding=[1.0, 0.0, 0.0, 0.0])
    r2 = MemoryRecord(memory_id="same-id", content="v2", embedding=[0.0, 1.0, 0.0, 0.0])

    await embedding_index.index(r1)
    await embedding_index.index(r2)

    results = await embedding_index.search([0.0, 1.0, 0.0, 0.0], limit=5)
    assert len(results) == 1
    # v2 embedding should be active (cosine=1 with [0,1,0,0])
    assert abs(results[0][1] - 1.0) < 0.01


@pytest.mark.asyncio
async def test_empty_search(embedding_index):
    results = await embedding_index.search([1.0, 0.0, 0.0, 0.0], limit=5)
    assert results == []


@pytest.mark.asyncio
async def test_record_without_embedding_skipped(embedding_index):
    r = MemoryRecord(content="no embedding", embedding=None)
    await embedding_index.index(r)
    results = await embedding_index.search([1.0, 0.0, 0.0, 0.0], limit=5)
    assert results == []


@pytest.mark.asyncio
async def test_offset_pagination(embedding_index):
    for i in range(5):
        r = MemoryRecord(content=f"item{i}", embedding=[float(i), 0.0, 0.0, 0.0])
        await embedding_index.index(r)

    query = [4.0, 0.0, 0.0, 0.0]
    page1 = await embedding_index.search(query, limit=2, offset=0)
    page2 = await embedding_index.search(query, limit=2, offset=2)
    page3 = await embedding_index.search(query, limit=2, offset=4)

    assert len(page1) == 2
    assert len(page2) == 2
    assert len(page3) == 1
    # Verify no overlap
    ids_page1 = {mid for mid, _ in page1}
    ids_page2 = {mid for mid, _ in page2}
    assert ids_page1.isdisjoint(ids_page2)
