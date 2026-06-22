import asyncio

import pytest
from datetime import datetime, timezone

from memoria.config import (
    ConsolidationPolicyConfig,
    DecayPolicyConfig,
    DictStoreConfig,
    FileStoreConfig,
    MemoriaConfig,
    RetentionPolicyConfig,
    SensoryStoreConfig,
)
from memoria.manager import MemoriaManager
from memoria.record import MemoryRecord


def _working_only_config(**kwargs):
    """DictStore-only config for tests that don't need MySQL."""
    stores = {"working": DictStoreConfig(max_items=200)}
    indexes = {"working": ["keyword"]}
    policies = {}
    stores.update(kwargs.get("stores", {}))
    indexes.update(kwargs.get("indexes", {}))
    policies.update(kwargs.get("policies", {}))
    return MemoriaConfig(stores=stores, indexes=indexes, policies=policies)


# ── focus / defocus ──


@pytest.mark.asyncio
async def test_focus_increases_attention():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("test", layer="working")
    ok = await mgr.focus(mid, boost=0.4)
    assert ok
    r = await mgr._find_record(mid)
    assert r is not None
    assert r.attention_weight == 0.9  # 0.5 + 0.4
    await mgr.close()


@pytest.mark.asyncio
async def test_focus_clamped_to_one():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("test", layer="working")
    ok = await mgr.focus(mid, boost=10.0)
    assert ok
    r = await mgr._find_record(mid)
    assert r.attention_weight == 1.0
    await mgr.close()


@pytest.mark.asyncio
async def test_defocus_decreases_attention():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("test", layer="working")
    ok = await mgr.defocus(mid, drop=0.2)
    assert ok
    r = await mgr._find_record(mid)
    assert abs(r.attention_weight - 0.3) < 1e-9
    await mgr.close()


@pytest.mark.asyncio
async def test_defocus_clamped_to_zero():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("test", layer="working")
    ok = await mgr.defocus(mid, drop=10.0)
    assert ok
    r = await mgr._find_record(mid)
    assert r.attention_weight == 0.0
    await mgr.close()


@pytest.mark.asyncio
async def test_focus_nonexistent_returns_false():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    ok = await mgr.focus("nonexistent")
    assert not ok
    await mgr.close()


# ── type auto-fill in store() ──


@pytest.mark.asyncio
async def test_affective_type_autofill():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("feeling great", layer="working", types=["affective"])
    r = await mgr._find_record(mid)
    assert r.affective_valence == 0.0
    assert r.affective_arousal == 0.5
    await mgr.close()


@pytest.mark.asyncio
async def test_spatial_type_autofill():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("at the office", layer="working", types=["spatial"])
    r = await mgr._find_record(mid)
    assert r.context.get("location") == ""
    await mgr.close()


@pytest.mark.asyncio
async def test_combined_types_autofill():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("happy at home", layer="working",
                          types=["affective", "spatial"])
    r = await mgr._find_record(mid)
    assert r.affective_valence == 0.0
    assert r.affective_arousal == 0.5
    assert r.context.get("location") == ""
    await mgr.close()


@pytest.mark.asyncio
async def test_non_affective_no_autofill():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("just text", layer="working", types=["semantic"])
    r = await mgr._find_record(mid)
    assert r.affective_valence is None
    assert r.affective_arousal is None
    await mgr.close()


# ── min_type_weight filtering in recall ──


@pytest.mark.asyncio
async def test_min_type_weight_filter():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid = await mgr.store("skilled procedure", layer="working", types=["procedural"])
    r = await mgr._find_record(mid)
    r.type_weights = {"procedural": 0.9}
    store = mgr._stores["working"]
    await store.update(r)

    results = await mgr.recall(query="skilled", layers=["working"],
                               min_type_weight=0.5, limit=10)
    assert len(results) >= 1
    for r in results:
        assert r.type_weights
        assert max(r.type_weights.values()) >= 0.5
    await mgr.close()


@pytest.mark.asyncio
async def test_min_type_weight_excludes_empty_weights():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("plain text", layer="working", types=["semantic"])
    results = await mgr.recall(query="plain", layers=["working"],
                               min_type_weight=0.5, limit=10)
    assert len(results) == 0  # record has empty type_weights
    await mgr.close()


# ── link ──


@pytest.mark.asyncio
async def test_link_two_memories():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid1 = await mgr.store("memory A", layer="working")
    mid2 = await mgr.store("memory B", layer="working")
    ok = await mgr.link(mid1, "relates_to", mid2)
    assert ok
    r1 = await mgr._find_record(mid1)
    assert mid2 in r1.related_memories
    await mgr.close()


@pytest.mark.asyncio
async def test_link_nonexistent_source():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid2 = await mgr.store("memory B", layer="working")
    ok = await mgr.link("nonexistent", "relates_to", mid2)
    assert not ok
    await mgr.close()


@pytest.mark.asyncio
async def test_link_idempotent():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    mid1 = await mgr.store("A", layer="working")
    mid2 = await mgr.store("B", layer="working")
    await mgr.link(mid1, "knows", mid2)
    await mgr.link(mid1, "knows", mid2)  # Second link should be no-op
    r1 = await mgr._find_record(mid1)
    assert r1.related_memories.count(mid2) == 1
    await mgr.close()


# ── export / import ──


@pytest.mark.asyncio
async def test_export_import_roundtrip():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("alpha", layer="working", types=["episodic"], importance=0.9)
    await mgr.store("beta", layer="working", types=["semantic"], tags=["tag1"])

    exported = await mgr.export_memories(layers=["working"])
    assert len(exported) == 2
    for d in exported:
        assert "memory_id" in d
        assert "content" in d

    mgr2 = MemoriaManager(_working_only_config())
    await mgr2.initialize()
    count = await mgr2.import_memories(exported)
    assert count == 2

    recs = await mgr2.recall(query="alpha", limit=5)
    assert len(recs) == 1
    assert recs[0].content == "alpha"

    await mgr2.close()
    await mgr.close()


@pytest.mark.asyncio
async def test_export_filters_by_session():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("s1 item", layer="working", session_id="s1")
    await mgr.store("s2 item", layer="working", session_id="s2")
    exported = await mgr.export_memories(session_id="s1")
    assert len(exported) == 1
    assert exported[0]["content"] == "s1 item"
    await mgr.close()


@pytest.mark.asyncio
async def test_import_skips_unknown_layer():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    data = [
        {"memory_id": "test-1", "layer": "unknown_layer", "content": "x",
         "content_hash": "", "content_size_bytes": 10, "lifecycle": "recorded",
         "types": [], "importance": 0.5, "strength": 0.5, "version": 1,
         "tags": [], "context": {}, "related_memories": [], "consolidated_from": [],
         "type_weights": {}, "metadata": {}, "created_at": "2025-01-01T00:00:00Z",
         "updated_at": "2025-01-01T00:00:00Z"},
    ]
    count = await mgr.import_memories(data)
    assert count == 0
    await mgr.close()


# ── query_archive ──


@pytest.mark.asyncio
async def test_query_archive_returns_archived():
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        config = MemoriaConfig(
            stores={"archive": FileStoreConfig(base_dir=tmpdir)},
            indexes={},
            policies={},
        )
        mgr = MemoriaManager(config)
        await mgr.initialize()
        archive = mgr._stores["archive"]
        r = MemoryRecord(content="archived python doc", lifecycle="archived",
                         content_size_bytes=100, tags=["python"])
        await archive.insert(r)

        results = await mgr.query_archive(query="python")
        assert len(results) >= 1

        empty = await mgr.query_archive(query="java")
        assert len(empty) == 0

        await mgr.close()


@pytest.mark.asyncio
async def test_query_archive_no_archive_store():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    results = await mgr.query_archive(query="test")
    assert results == []
    await mgr.close()


# ── contextual_recall ──


@pytest.mark.asyncio
async def test_contextual_recall_reference_pipeline():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("Python async await tutorial", layer="working",
                    types=["semantic"], owner_id="u1")
    ctx = await mgr.contextual_recall("Python", owner_id="u1")
    assert len(ctx.reference_memories) >= 1
    await mgr.close()


@pytest.mark.asyncio
async def test_contextual_recall_profile_pipeline():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("User prefers detailed explanations", layer="working",
                    types=["social"], owner_id="u1")
    ctx = await mgr.contextual_recall("test", owner_id="u1")
    assert ctx.user_profile.interaction_count >= 1
    await mgr.close()


@pytest.mark.asyncio
async def test_contextual_recall_skills_pipeline():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("skill: test runner", layer="working", types=["procedural"],
                    context={"condition": "run test", "name": "test_runner",
                             "steps": ["setup", "execute", "teardown"]})
    ctx = await mgr.contextual_recall("run test")
    assert len(ctx.skills) >= 1
    assert ctx.skills[0].name == "test_runner"
    await mgr.close()


@pytest.mark.asyncio
async def test_contextual_recall_emotion_pipeline():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    for i in range(3):
        r = MemoryRecord(
            layer="working", types=["affective"],
            content=f"happy {i}",
            affective_valence=0.6, affective_arousal=0.5,
            importance=0.5, strength=0.5, lifecycle="recorded",
            created_at=datetime.now(timezone.utc),
            owner_id="u1",
        )
        r.content_hash = f"emo-{i}"
        store = mgr._stores["working"]
        await store.insert(r)
    ctx = await mgr.contextual_recall("test", owner_id="u1")
    assert ctx.emotional_state.sample_count >= 1
    assert ctx.emotional_state.dominant_emotion in ("happy", "excited", "alert")
    await mgr.close()


@pytest.mark.asyncio
async def test_contextual_recall_constraints_pipeline():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("Do not use eval()", layer="working", types=["meta"],
                    context={"type": "avoidance"}, owner_id="u1")
    ctx = await mgr.contextual_recall("test", owner_id="u1")
    assert len(ctx.constraints.avoidances) >= 1
    await mgr.close()


@pytest.mark.asyncio
async def test_contextual_recall_returns_valid_prompt():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("Kubernetes pod networking", layer="working",
                    types=["semantic"], owner_id="u1")
    ctx = await mgr.contextual_recall("Kubernetes", owner_id="u1")
    prompt = ctx.to_prompt()
    assert len(prompt) > 0
    assert "Kubernetes" in prompt
    await mgr.close()


# ── maintenance pipeline ──


@pytest.mark.asyncio
async def test_maintenance_runs_decay_and_migration():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("fresh memory", layer="working", importance=0.5)

    result = await mgr.maintenance()
    assert "decayed" in result
    assert "forgotten" in result
    assert "flushed" in result
    assert "demoted" in result
    assert "promoted" in result
    await mgr.close()


@pytest.mark.asyncio
async def test_stats_returns_layer_counts():
    mgr = MemoriaManager(_working_only_config())
    await mgr.initialize()
    await mgr.store("item 1", layer="working")
    await mgr.store("item 2", layer="working")
    stats = await mgr.stats()
    assert "working" in stats
    assert stats["working"]["total"] >= 2
    await mgr.close()


# ── Manager edge case tests ──


@pytest.mark.asyncio
async def test_recall_with_time_range():
    """recall() should filter results by time_range (start, end)."""
    from datetime import datetime, timezone, timedelta

    config = _working_only_config()
    # Disable TTL so it doesn't interfere with time_range filtering
    config.stores["working"].ttl_seconds = 0
    mgr = MemoriaManager(config)
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    mid = datetime(2023, 6, 15, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    for content, dt in [("old event", old), ("mid event", mid), ("recent event", recent)]:
        r = MemoryRecord(
            content=content, layer="working", content_size_bytes=100,
            strength=0.5, created_at=dt,
        )
        await mgr._stores["working"].insert(r)
        await mgr._index_record(r)

    # time_range with start only: exclude old (2020)
    results = await mgr.recall("event", layers=["working"],
                              time_range=(datetime(2022, 1, 1, tzinfo=timezone.utc), None))
    assert len(results) == 2  # mid + recent
    assert all(r.created_at >= datetime(2022, 1, 1, tzinfo=timezone.utc) for r in results)

    # time_range with both start and end
    results = await mgr.recall("event", layers=["working"],
                              time_range=(datetime(2022, 1, 1, tzinfo=timezone.utc),
                                          datetime(2024, 1, 1, tzinfo=timezone.utc)))
    assert len(results) == 1  # only mid
    assert results[0].content == "mid event"
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_combined_filters():
    """recall() should combine types, tags, and lifecycle filters."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r = MemoryRecord(
        content="filtered", layer="working", types=["episodic"],
        tags=["important"], lifecycle="recorded", content_size_bytes=100, strength=0.5,
    )
    await mgr._stores["working"].insert(r)
    await mgr._index_record(r)

    results = await mgr.recall("filtered", layers=["working"],
                              types=["episodic"], tags=["important"],
                              lifecycle="recorded")
    assert len(results) == 1
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_no_indexes_configured():
    """recall() should return empty when layer has no indexes."""
    config = MemoriaConfig(
        stores={"empty_layer": DictStoreConfig(ttl_seconds=0)},
        indexes={"empty_layer": []},
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r = MemoryRecord(content="orphan", layer="empty_layer", content_size_bytes=100, strength=0.5)
    await mgr._stores["empty_layer"].insert(r)

    results = await mgr.recall("orphan", layers=["empty_layer"])
    assert results == []
    await mgr.close()


@pytest.mark.asyncio
async def test_remember_non_forgotten():
    """remember() on a non-forgotten record should still work and boost strength."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("active memory", layer="working")
    ok = await mgr.remember(mid)
    assert ok
    await mgr.close()


@pytest.mark.asyncio
async def test_link_self():
    """link() with same source and target should be allowed (self-referential)."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("self related", layer="working")
    ok = await mgr.link(mid, "self_reference", mid)
    assert ok
    await mgr.close()


@pytest.mark.asyncio
async def test_forget_already_forgotten():
    """forget() on already forgotten record should still return True."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("will forget", layer="working")
    await mgr.forget(mid)
    # Second forget
    ok = await mgr.forget(mid)
    assert ok  # Idempotent
    await mgr.close()


@pytest.mark.asyncio
async def test_update_version_mismatch():
    """update() with version mismatch should return False."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("version test", layer="working")
    store = mgr._stores["working"]
    # Get the real record from store, then create an independent copy
    real = await store.get(mid)
    # Create a fresh copy with a wrong version
    tampered = MemoryRecord.from_dict(real.to_dict())
    tampered.version = 999
    # Update the real record (increments version)
    await store.update(real)
    # Now try to update with tampered old version should fail
    ok = await store.update(tampered)
    assert not ok
    await mgr.close()


@pytest.mark.asyncio
async def test_query_archive_with_time_range():
    """query_archive() should filter by time_range on archive store."""
    from datetime import datetime, timezone

    config = MemoriaConfig(
        stores={"archive": DictStoreConfig(ttl_seconds=0)},
        indexes={"archive": ["keyword"]},
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    r = MemoryRecord(
        content="archived old", layer="archive", lifecycle="archived",
        content_size_bytes=100, strength=0.5, created_at=old,
    )
    await mgr._stores["archive"].insert(r)

    results = await mgr.query_archive(
        "archived",
        time_range=(datetime(2019, 1, 1, tzinfo=timezone.utc),
                    datetime(2021, 1, 1, tzinfo=timezone.utc)),
    )
    assert len(results) == 1
    await mgr.close()


@pytest.mark.asyncio
async def test_query_archive_with_tags():
    """query_archive() should filter by tags on archive store."""
    config = MemoriaConfig(
        stores={"archive": DictStoreConfig(ttl_seconds=0)},
        indexes={"archive": ["keyword"]},
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r1 = MemoryRecord(
        content="tagged archive", layer="archive", lifecycle="archived",
        tags=["preserved"], content_size_bytes=100, strength=0.5,
    )
    r2 = MemoryRecord(
        content="other archive", layer="archive", lifecycle="archived",
        tags=["other"], content_size_bytes=100, strength=0.5,
    )
    await mgr._stores["archive"].insert(r1)
    await mgr._stores["archive"].insert(r2)

    results = await mgr.query_archive("archive", tags=["preserved"])
    assert len(results) == 1
    assert results[0].content == "tagged archive"
    await mgr.close()


@pytest.mark.asyncio
async def test_export_memories_with_owner():
    """export_memories() should filter by owner_id."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r1 = MemoryRecord(
        content="user a", layer="working", content_size_bytes=100,
        strength=0.5, owner_id="user-a",
    )
    r2 = MemoryRecord(
        content="user b", layer="working", content_size_bytes=100,
        strength=0.5, owner_id="user-b",
    )
    await mgr._stores["working"].insert(r1)
    await mgr._stores["working"].insert(r2)

    data = await mgr.export_memories(layers=["working"], owner_id="user-a")
    assert len(data) == 1
    assert data[0]["owner_id"] == "user-a"
    await mgr.close()


@pytest.mark.asyncio
async def test_close_idempotent():
    """close() called twice should not raise."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()
    await mgr.close()
    assert mgr._initialized is False
    assert len(mgr._stores) == 0
    assert len(mgr._indexes) == 0
    # Second close should not raise
    await mgr.close()


# ── recall edge cases ──


@pytest.mark.asyncio
async def test_recall_include_forgotten():
    """recall() with include_forgotten=True should return forgotten records."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r = MemoryRecord(
        content="forgotten item", layer="working", lifecycle="forgotten",
        content_size_bytes=100, strength=0.1, types=["episodic"],
    )
    await mgr._stores["working"].insert(r)
    await mgr._index_record(r)

    # Without include_forgotten, forgotten records should be excluded
    results_normal = await mgr.recall("forgotten", layers=["working"])
    assert len(results_normal) == 0

    # With include_forgotten=True, they should appear
    results_with = await mgr.recall("forgotten", layers=["working"], include_forgotten=True)
    assert len(results_with) >= 1
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_with_min_strength():
    """recall() with min_strength should filter out weak records."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    r1 = MemoryRecord(
        content="strong item", layer="working", strength=0.8,
        types=["semantic"], content_size_bytes=100,
    )
    r2 = MemoryRecord(
        content="weak item", layer="working", strength=0.1,
        types=["semantic"], content_size_bytes=100,
    )
    await mgr._stores["working"].insert(r1)
    await mgr._stores["working"].insert(r2)
    await mgr._index_record(r1)
    await mgr._index_record(r2)

    results = await mgr.recall("item", layers=["working"], min_strength=0.5)
    assert all(r.strength >= 0.5 for r in results)
    await mgr.close()


# ── store() edge cases ──


@pytest.mark.asyncio
async def test_store_content_dict():
    """store() should accept dict content."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store({"key": "value", "nested": {"a": 1}}, layer="working")
    r = await mgr._find_record(mid)
    assert r is not None
    assert r.content == {"key": "value", "nested": {"a": 1}}
    await mgr.close()


@pytest.mark.asyncio
async def test_store_content_list():
    """store() should accept list content."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store(["item1", "item2", "item3"], layer="working")
    r = await mgr._find_record(mid)
    assert r is not None
    assert r.content == ["item1", "item2", "item3"]
    await mgr.close()


@pytest.mark.asyncio
async def test_store_content_int():
    """store() should accept int content (converted to str for hash)."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store(42, layer="working")
    r = await mgr._find_record(mid)
    assert r is not None
    assert r.content == 42
    await mgr.close()


@pytest.mark.asyncio
async def test_store_invalid_layer():
    """store() with unconfigured layer should raise ValueError."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    with pytest.raises(ValueError, match="No store configured for layer"):
        await mgr.store("test", layer="nonexistent_layer")
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_by_memory_id_direct():
    """recall() with memory_id should return record directly bypassing indexes."""
    config = _working_only_config()
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("direct lookup", layer="working")
    results = await mgr.recall(memory_id=mid)
    assert len(results) == 1
    assert results[0].content == "direct lookup"
    await mgr.close()
