import pytest
from memoria.record import MemoryRecord


def test_type_weights_default():
    r = MemoryRecord(content="test")
    assert r.type_weights == {}


def test_type_weights_custom():
    r = MemoryRecord(
        content="test",
        types=["semantic", "episodic"],
        type_weights={"semantic": 0.9, "episodic": 0.3},
    )
    assert r.type_weights == {"semantic": 0.9, "episodic": 0.3}


def test_affective_valence_default():
    r = MemoryRecord(content="test")
    assert r.affective_valence is None


def test_affective_valence_custom():
    r = MemoryRecord(content="happy", affective_valence=0.8, affective_arousal=0.6)
    assert r.affective_valence == 0.8
    assert r.affective_arousal == 0.6


def test_affective_valence_range():
    r = MemoryRecord(content="sad", affective_valence=-1.0, affective_arousal=0.0)
    assert r.affective_valence == -1.0
    r2 = MemoryRecord(content="excited", affective_valence=1.0, affective_arousal=1.0)
    assert r2.affective_valence == 1.0
    assert r2.affective_arousal == 1.0


def test_type_weights_serialization():
    r = MemoryRecord(
        content="test",
        types=["semantic"],
        type_weights={"semantic": 0.7},
        affective_valence=0.5,
        affective_arousal=0.3,
    )
    d = r.to_dict()
    r2 = MemoryRecord.from_dict(d)
    assert r2.type_weights == {"semantic": 0.7}
    assert r2.affective_valence == 0.5
    assert r2.affective_arousal == 0.3


def test_v020_new_fields_do_not_break_old_roundtrip():
    """v0.2.0 new fields should survive full round-trip."""
    r = MemoryRecord(
        content="legacy",
        layer="long_term",
        types=["procedural", "relational"],
        type_weights={"procedural": 0.5, "relational": 0.8},
        affective_valence=-0.2,
        affective_arousal=0.4,
        importance=0.7,
    )
    d = r.to_dict()
    r2 = MemoryRecord.from_dict(d)
    assert r2.type_weights == r.type_weights
    assert r2.affective_valence == r.affective_valence
    assert r2.affective_arousal == r.affective_arousal
    assert r2.importance == r.importance
    assert r2.memory_id == r.memory_id


def test_full_roundtrip_all_fields():
    """All 31 dataclass fields should survive to_dict→from_dict roundtrip."""
    from datetime import datetime, timezone, timedelta

    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        memory_id="test-full-id",
        content="full roundtrip test",
        layer="short_term",
        types=["episodic", "semantic", "procedural", "relational",
               "affective", "spatial", "social", "meta"],
        type_weights={t: 0.5 for t in ["episodic", "semantic", "procedural",
                                         "relational", "affective", "spatial",
                                         "social", "meta"]},
        lifecycle="consolidated",
        content_hash="abc123def456",
        content_size_bytes=42,
        summary="test summary",
        importance=0.85,
        strength=0.72,
        half_life_hours=336.0,
        attention_weight=0.9,
        access_count=5,
        session_id="sess-1",
        owner_id="user-1",
        source="llm_output",
        tags=["test", "roundtrip"],
        context={"key": "value", "nested": {"a": 1}},
        related_memories=["rel-1", "rel-2"],
        consolidated_from=["src-1", "src-2", "src-3"],
        consolidated_to="target-1",
        metadata={"model": "gpt-4", "tokens": 150},
        affective_valence=0.7,
        affective_arousal=0.3,
        event_time=now - timedelta(hours=2),
        created_at=now,
        updated_at=now,
        last_accessed_at=now,
        decayed_at=now,
        embedding=[0.1, 0.2, 0.3, 0.4],
        embedding_model="text-embedding-3-small",
        version=3,
    )
    d = r.to_dict()
    r2 = MemoryRecord.from_dict(d)

    # All scalar fields
    assert r2.memory_id == r.memory_id
    assert r2.content == r.content
    assert r2.layer == r.layer
    assert r2.types == r.types
    assert r2.type_weights == r.type_weights
    assert r2.lifecycle == r.lifecycle
    assert r2.content_hash == r.content_hash
    assert r2.content_size_bytes == r.content_size_bytes
    assert r2.summary == r.summary
    assert r2.importance == r.importance
    assert r2.strength == r.strength
    assert r2.half_life_hours == r.half_life_hours
    assert r2.attention_weight == r.attention_weight
    assert r2.access_count == r.access_count
    assert r2.session_id == r.session_id
    assert r2.owner_id == r.owner_id
    assert r2.source == r.source
    assert r2.tags == r.tags
    assert r2.context == r.context
    assert r2.related_memories == r.related_memories
    assert r2.consolidated_from == r.consolidated_from
    assert r2.consolidated_to == r.consolidated_to
    assert r2.metadata == r.metadata
    assert r2.affective_valence == r.affective_valence
    assert r2.affective_arousal == r.affective_arousal
    assert r2.embedding == r.embedding
    assert r2.embedding_model == r.embedding_model
    assert r2.version == r.version
    # Datetime fields
    assert r2.event_time == r.event_time
    assert r2.created_at == r.created_at
    assert r2.updated_at == r.updated_at
    assert r2.last_accessed_at == r.last_accessed_at
    assert r2.decayed_at == r.decayed_at
