"""Tests for MemoryGraph.persist() and load()."""
import pytest
from unittest.mock import AsyncMock, MagicMock

from memoria.graph.memory_graph import MemoryGraph
from memoria.record import MemoryRecord


@pytest.mark.asyncio
async def test_persist_inserts_triples():
    """persist() should create MemoryRecord for each triple and insert to store."""
    graph = MemoryGraph()
    graph.add_relation("node-1", "references", "node-2")
    graph.add_relation("node-2", "depends_on", "node-3")

    store = MagicMock()
    store.insert = AsyncMock()
    store._table_prefix = "lt_"

    await graph.persist(store)

    assert store.insert.call_count == 2
    r1 = store.insert.call_args_list[0][0][0]
    assert r1.content["source"] == "node-1"
    assert r1.content["predicate"] == "references"
    assert r1.content["target"] == "node-2"
    assert r1.types == ["relational", "meta"]
    assert r1.source == "memory_graph"


@pytest.mark.asyncio
async def test_persist_empty_graph():
    """persist() with no triples should not call store.insert."""
    graph = MemoryGraph()
    store = MagicMock()
    store.insert = AsyncMock()

    await graph.persist(store)
    store.insert.assert_not_called()


@pytest.mark.asyncio
async def test_persist_uses_layer_from_store_prefix():
    """persist() should derive layer from store._table_prefix."""
    graph = MemoryGraph()
    graph.add_relation("a", "likes", "b")

    store = MagicMock()
    store.insert = AsyncMock()
    store._table_prefix = "lt_"

    await graph.persist(store)
    r = store.insert.call_args[0][0]
    assert r.layer == "lt"


@pytest.mark.asyncio
async def test_persist_store_without_table_prefix():
    """persist() should default to 'relation' layer if store has no _table_prefix."""
    graph = MemoryGraph()
    graph.add_relation("x", "has", "y")

    store = MagicMock()
    store.insert = AsyncMock()
    del store._table_prefix

    await graph.persist(store)
    r = store.insert.call_args[0][0]
    assert r.layer == "relation"


@pytest.mark.asyncio
async def test_load_restores_relations():
    """load() should restore relations from MemoryRecord list."""
    graph = MemoryGraph()
    records = [
        MemoryRecord(
            content={"source": "a", "predicate": "knows", "target": "b"},
            layer="relation",
            types=["relational", "meta"],
        ),
        MemoryRecord(
            content={"source": "b", "predicate": "likes", "target": "c"},
            layer="relation",
            types=["relational", "meta"],
        ),
    ]

    await graph.load(records)

    assert graph.edge_count == 2
    assert graph.node_count == 3
    neighbors = graph.get_neighbors("a")
    assert len(neighbors) == 1
    assert neighbors[0][1] == "knows"
    assert neighbors[0][2] == "b"


@pytest.mark.asyncio
async def test_load_empty_list():
    """load() with empty list should be a no-op."""
    graph = MemoryGraph()
    await graph.load([])
    assert graph.edge_count == 0
    assert graph.node_count == 0


@pytest.mark.asyncio
async def test_load_skips_non_dict_content():
    """load() should skip records whose content is not a dict with 'source' key."""
    graph = MemoryGraph()
    records = [
        MemoryRecord(
            content="plain string, not a dict",
            layer="working",
            types=["semantic"],
        ),
        MemoryRecord(
            content={"source": "x", "predicate": "relates_to", "target": "y"},
            layer="relation",
            types=["relational"],
        ),
        MemoryRecord(
            content=None,
            layer="working",
        ),
    ]

    await graph.load(records)

    assert graph.edge_count == 1
    neighbors = graph.get_neighbors("x")
    assert len(neighbors) == 1
    assert neighbors[0][2] == "y"


@pytest.mark.asyncio
async def test_load_after_persist_roundtrip():
    """Records persisted via persist() should be restorable via load()."""
    graph1 = MemoryGraph()
    graph1.add_relation("m1", "references", "m2")
    graph1.add_relation("m1", "similar_to", "m3")
    graph1.add_relation("m2", "conflicts_with", "m3")

    store = MagicMock()
    store.insert = AsyncMock()

    captured = []

    async def capture(record):
        captured.append(record)

    store.insert.side_effect = capture
    store._table_prefix = "lt_"

    await graph1.persist(store)
    assert len(captured) == 3

    graph2 = MemoryGraph()
    await graph2.load(captured)

    assert graph2.edge_count == 3
    assert graph2.node_count == 3
    assert len(graph2.get_neighbors("m1")) == len(graph1.get_neighbors("m1"))
