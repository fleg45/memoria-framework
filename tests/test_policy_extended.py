import pytest
from datetime import datetime, timezone, timedelta

from memoria.config import (
    ConsolidationPolicyConfig,
    DictStoreConfig,
    RetentionPolicyConfig,
)
from memoria.policy.consolidation import ConsolidationPolicy
from memoria.policy.retention import RetentionPolicy
from memoria.record import MemoryRecord
from memoria.store.dict_store import DictStore
from memoria.store.file_store import FileStore
import tempfile


# ── ConsolidationPolicy ──


@pytest.mark.asyncio
async def test_consolidation_groups_and_merges():
    """L2 records with same session_id+owner_id should be consolidated into one L3 record."""
    from memoria.config import DictStoreConfig
    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.3,
        max_group_size=10,
        use_llm_for_summary=False,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    records = []
    for i in range(3):
        r = MemoryRecord(
            content=f"Item {i}: user discussed topic {i}",
            layer="short_term",
            types=["episodic"],
            lifecycle="recorded",
            importance=0.5,
            session_id="s1",
            owner_id="u1",
            created_at=now,
        )
        records.append(r)

    result = await policy.evaluate_batch(records)

    l3_count = await l3_store.count()
    assert l3_count == 1

    l3_records = await l3_store.list_all(limit=10, offset=0)
    consolidated = l3_records[0]
    assert consolidated.layer == "long_term"
    assert consolidated.source == "consolidation"
    assert len(consolidated.consolidated_from) == 3

    for r in result:
        if r.memory_id in consolidated.consolidated_from:
            assert r.lifecycle == "consolidated"
            assert r.consolidated_to == consolidated.memory_id

    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_respects_delay():
    """Records created recently should not be consolidated."""
    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=6,
        importance_threshold=0.3,
        use_llm_for_summary=False,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="very recent",
        layer="short_term",
        types=["episodic"],
        lifecycle="recorded",
        importance=0.5,
        created_at=now,
    )
    await policy.evaluate_batch([r])
    l3_count = await l3_store.count()
    assert l3_count == 0
    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_below_importance_skipped():
    """Records below importance_threshold should not be consolidated."""
    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.6,
        use_llm_for_summary=False,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    old = datetime.now(timezone.utc) - timedelta(hours=10)
    r = MemoryRecord(
        content="low importance",
        layer="short_term",
        types=["episodic"],
        lifecycle="recorded",
        importance=0.2,
        created_at=old,
    )
    await policy.evaluate_batch([r])
    assert await l3_store.count() == 0
    assert r.lifecycle == "recorded"
    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_merges_types():
    """Consolidated record should merge types from all source records."""
    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.3,
        use_llm_for_summary=False,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    r1 = MemoryRecord(
        content="a", layer="short_term", types=["episodic", "semantic"],
        lifecycle="recorded", importance=0.5, session_id="s1", created_at=now,
    )
    r2 = MemoryRecord(
        content="b", layer="short_term", types=["episodic", "spatial"],
        lifecycle="recorded", importance=0.5, session_id="s1", created_at=now,
    )
    await policy.evaluate_batch([r1, r2])

    l3_records = await l3_store.list_all(limit=10, offset=0)
    merged = l3_records[0]
    assert set(merged.types) == {"episodic", "semantic", "spatial"}
    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_single_member_skipped():
    """Groups with only one member should not be consolidated."""
    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.3,
        use_llm_for_summary=False,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="lonely", layer="short_term", types=["episodic"],
        lifecycle="recorded", importance=0.5, session_id="s1", created_at=now,
    )
    await policy.evaluate_batch([r])
    assert await l3_store.count() == 0
    await l3_store.close()


# ── RetentionPolicy ──


@pytest.mark.asyncio
async def test_retention_archive_old():
    """Old records in L3 should be archived to L4 FileStore."""
    from memoria.config import DictStoreConfig
    archive_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await archive_store.initialize()

    working_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await working_store.initialize()

    config = RetentionPolicyConfig(
        archive_after_hours=1,
        purge_after_hours=None,
        max_total_records=None,
        max_total_size_mb=None,
    )
    policy = RetentionPolicy(config, stores={"working": working_store}, archive_store=archive_store)

    old = datetime.now(timezone.utc) - timedelta(hours=5)
    r = MemoryRecord(
        content="old record",
        layer="working",
        lifecycle="recorded",
        created_at=old,
        content_size_bytes=100,
    )
    await working_store.insert(r)
    await policy.evaluate_batch([r])

    archived = await archive_store.list_all(limit=10, offset=0)
    assert len(archived) == 1
    assert archived[0].lifecycle == "archived"
    assert r.lifecycle == "archived"

    await archive_store.close()
    await working_store.close()


@pytest.mark.asyncio
async def test_retention_fresh_not_archived():
    """Fresh records should not be archived."""
    from memoria.config import DictStoreConfig
    archive_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await archive_store.initialize()

    config = RetentionPolicyConfig(archive_after_hours=10, purge_after_hours=None)
    policy = RetentionPolicy(config, stores={}, archive_store=archive_store)

    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="fresh", lifecycle="recorded", created_at=now, content_size_bytes=100,
    )
    await policy.evaluate_batch([r])
    assert r.lifecycle == "recorded"
    assert await archive_store.count() == 0
    await archive_store.close()


@pytest.mark.asyncio
async def test_retention_purge_archived():
    """Archived records beyond purge threshold should be physically deleted."""
    from memoria.config import DictStoreConfig
    archive_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await archive_store.initialize()

    config = RetentionPolicyConfig(
        archive_after_hours=1,
        purge_after_hours=5,
        max_total_records=None,
        max_total_size_mb=None,
    )
    policy = RetentionPolicy(config, stores={}, archive_store=archive_store)

    old = datetime.now(timezone.utc) - timedelta(hours=10)
    r = MemoryRecord(
        content="old archived",
        lifecycle="archived",
        created_at=old,
        content_size_bytes=100,
    )
    await archive_store.insert(r)
    await policy.evaluate_batch([r])

    assert r.lifecycle == "purged"
    found = await archive_store.get(r.memory_id)
    assert found is None
    await archive_store.close()


@pytest.mark.asyncio
async def test_retention_global_capacity_max_records():
    """When total records exceed max_total_records, weakest should be purged."""
    from memoria.config import DictStoreConfig
    store = DictStore(DictStoreConfig(ttl_seconds=0))
    await store.initialize()

    config = RetentionPolicyConfig(
        archive_after_hours=None,
        purge_after_hours=None,
        max_total_records=3,
        max_total_size_mb=None,
    )
    policy = RetentionPolicy(config, stores={"working": store})

    # Insert 5 records with varying strength
    records = []
    for i in range(5):
        r = MemoryRecord(
            content=f"rec {i}",
            layer="working",
            lifecycle="recorded",
            strength=0.1 + i * 0.2,
            content_size_bytes=100,
        )
        await store.insert(r)
        records.append(r)

    await policy.evaluate_batch(records)

    remaining = await store.list_all(limit=10, offset=0)
    assert len(remaining) <= 3
    # Weakest (strength 0.1, 0.3) should be removed
    strengths = {r.strength for r in remaining}
    assert 0.1 not in strengths
    assert 0.3 not in strengths


# ── DecayPolicy edge cases ──


@pytest.mark.asyncio
async def test_decay_zero_half_life():
    """half_life_hours=0 on the record should cause decay_factor=1.0 (no time decay)."""
    from memoria.policy.decay import DecayPolicy
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    policy = DecayPolicy()
    policy.config.interference_enabled = False

    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="no time decay", layer="short_term", strength=0.5,
        importance=0.5, half_life_hours=0,  # zero → decay_factor=1.0
        created_at=now,
        lifecycle="recorded",
    )
    await policy.evaluate(r)
    # With half_life=0 and no age, strength stays at importance level
    assert r.strength == 0.5
    assert r.lifecycle == "recorded"


@pytest.mark.asyncio
async def test_decay_archived_unchanged():
    """Records with lifecycle='archived' should not be modified by decay."""
    from memoria.policy.decay import DecayPolicy
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    policy = DecayPolicy()
    policy.config.interference_enabled = False

    r = MemoryRecord(
        content="already archived", layer="long_term", strength=0.3,
        lifecycle="archived",
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    await policy.evaluate(r)
    assert r.lifecycle == "archived"  # Should not change


@pytest.mark.asyncio
async def test_decay_batch_empty_list():
    """evaluate_batch with empty list should return empty list."""
    from memoria.policy.decay import DecayPolicy

    policy = DecayPolicy()
    results = await policy.evaluate_batch([])
    assert results == []


# ── ConsolidationPolicy edge cases ──


@pytest.mark.asyncio
async def test_consolidation_empty_list():
    """evaluate_batch with empty list should return unchanged."""
    from memoria.policy.consolidation import ConsolidationPolicy
    from memoria.store.dict_store import DictStore

    l3_store = DictStore()
    await l3_store.initialize()
    l3_store.config.ttl_seconds = 0

    policy = ConsolidationPolicy(l3_store=l3_store)
    results = await policy.evaluate_batch([])
    assert results == []
    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_no_l3_store():
    """evaluate_batch with l3_store=None should return records unchanged."""
    from memoria.policy.consolidation import ConsolidationPolicy
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    policy = ConsolidationPolicy(l3_store=None)
    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="test", layer="short_term", types=["episodic"],
        lifecycle="recorded", importance=0.5, session_id="s1", created_at=now,
    )
    results = await policy.evaluate_batch([r])
    assert len(results) == 1
    assert results[0] is r


@pytest.mark.asyncio
async def test_consolidation_respects_max_group_size():
    """When group exceeds max_group_size, only top N by importance should be merged."""
    from memoria.policy.consolidation import ConsolidationPolicy
    from memoria.store.dict_store import DictStore
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    l3_store = DictStore()
    await l3_store.initialize()
    l3_store.config.ttl_seconds = 0

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.1,
        max_group_size=3,
    )
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    records = []
    for i in range(5):
        records.append(MemoryRecord(
            content=f"rec {i}", layer="short_term", types=["episodic"],
            lifecycle="recorded", importance=0.1 + i * 0.1, session_id="s1",
            created_at=now,
        ))

    await policy.evaluate_batch(records)
    l3_records = await l3_store.list_all(limit=10, offset=0)
    assert len(l3_records) == 1
    assert len(l3_records[0].consolidated_from) == 3  # Only top 3
    await l3_store.close()


# ── RetentionPolicy edge cases ──


@pytest.mark.asyncio
async def test_retention_empty_list():
    """evaluate_batch with empty list should return unchanged."""
    from memoria.policy.retention import RetentionPolicy

    policy = RetentionPolicy()
    results = await policy.evaluate_batch([])
    assert results == []


@pytest.mark.asyncio
async def test_retention_archive_disabled():
    """When archive_after_hours is None, no records should be archived."""
    from memoria.policy.retention import RetentionPolicy
    from memoria.store.dict_store import DictStore
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    config = RetentionPolicyConfig(archive_after_hours=None)
    store = DictStore()
    await store.initialize()
    store.config.ttl_seconds = 0

    policy = RetentionPolicy(config)
    old_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    r = MemoryRecord(
        content="very old", layer="short_term", lifecycle="recorded", strength=0.5,
        created_at=old_time,
    )
    await store.insert(r)

    await policy.evaluate_batch([r])
    # Should not be archived since archive is disabled
    assert r.lifecycle == "recorded"
    await store.close()
    await store.close()


# ── RetentionPolicy max_total_size_mb ──


@pytest.mark.asyncio
async def test_retention_global_capacity_max_size_mb():
    """When total size exceeds max_total_size_mb, weakest should be purged."""
    from memoria.config import DictStoreConfig
    store = DictStore(DictStoreConfig(ttl_seconds=0))
    await store.initialize()

    config = RetentionPolicyConfig(
        archive_after_hours=None,
        purge_after_hours=None,
        max_total_records=None,
        max_total_size_mb=0.0001,  # ~100 bytes
    )
    policy = RetentionPolicy(config, stores={"working": store})

    # Insert 3 records, each 100 bytes = 300 bytes total, exceeds 100 byte limit
    records = []
    for i in range(3):
        r = MemoryRecord(
            content=f"size test record {i}",
            layer="working",
            lifecycle="recorded",
            strength=0.2 + i * 0.3,
            content_size_bytes=100,
        )
        await store.insert(r)
        records.append(r)

    await policy.evaluate_batch(records)

    remaining = await store.list_all(limit=10, offset=0)
    # At least the weakest should be evicted
    assert len(remaining) < 3
    strengths = {r.strength for r in remaining}
    assert 0.2 not in strengths  # Weakest removed
    await store.close()
    await store.close()


# ── DecayPolicy edge cases ──


@pytest.mark.asyncio
async def test_decay_forgotten_unchanged():
    """Records with lifecycle='forgotten' should not be modified by decay."""
    from memoria.policy.decay import DecayPolicy
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    policy = DecayPolicy()
    policy.config.interference_enabled = False

    r = MemoryRecord(
        content="already forgotten", layer="long_term", strength=0.1,
        lifecycle="forgotten",
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    await policy.evaluate(r)
    assert r.lifecycle == "forgotten"
    assert r.strength == 0.1  # Unchanged


@pytest.mark.asyncio
async def test_decay_purged_unchanged():
    """Records with lifecycle='purged' should not be modified by decay."""
    from memoria.policy.decay import DecayPolicy
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    policy = DecayPolicy()
    policy.config.interference_enabled = False

    r = MemoryRecord(
        content="already purged", layer="long_term", strength=0.0,
        lifecycle="purged",
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    await policy.evaluate(r)
    assert r.lifecycle == "purged"
    assert r.strength == 0.0  # Unchanged
