"""Tests for memoria.utils — hashing and serialization."""
import pytest
from datetime import datetime, timezone

from memoria.record import MemoryRecord
from memoria.utils.hashing import hash_content
from memoria.utils.serialization import deserialize_record, serialize_record


# ── hash_content ──


def test_hash_content_string():
    """hash_content on string should be consistent and deterministic."""
    h1 = hash_content("hello world")
    h2 = hash_content("hello world")
    assert h1 == h2
    assert len(h1) == 64
    assert isinstance(h1, str)


def test_hash_content_different_strings():
    """Different strings should produce different hashes."""
    h1 = hash_content("alpha")
    h2 = hash_content("beta")
    assert h1 != h2


def test_hash_content_dict():
    """hash_content on dict should be deterministic regardless of key order."""
    h1 = hash_content({"a": 1, "b": 2})
    h2 = hash_content({"b": 2, "a": 1})
    assert h1 == h2


def test_hash_content_list():
    """hash_content on list should be deterministic."""
    h1 = hash_content([1, 2, 3])
    h2 = hash_content([1, 2, 3])
    assert h1 == h2
    h3 = hash_content([3, 2, 1])
    assert h1 != h3  # Different order → different hash


def test_hash_content_nested():
    """hash_content on nested structures should be deterministic."""
    h1 = hash_content({"items": [1, 2], "meta": {"v": 1}})
    h2 = hash_content({"meta": {"v": 1}, "items": [1, 2]})
    assert h1 == h2


def test_hash_content_bytes():
    """hash_content on bytes should work directly."""
    h1 = hash_content(b"raw bytes")
    h2 = hash_content(b"raw bytes")
    assert h1 == h2


def test_hash_content_int():
    """hash_content on int should convert to str and hash."""
    h1 = hash_content(42)
    h2 = hash_content(42)
    assert h1 == h2
    h3 = hash_content("42")
    assert h1 == h3  # Both encode to "42"


def test_hash_content_float():
    """hash_content on float should work."""
    h1 = hash_content(3.14)
    assert isinstance(h1, str)
    assert len(h1) == 64


# ── serialize_record / deserialize_record ──


def test_serialize_deserialize_roundtrip():
    """serialize_record then deserialize_record should produce identical record."""
    now = datetime.now(timezone.utc)
    r = MemoryRecord(
        content="serialization test",
        layer="working",
        types=["semantic"],
        type_weights={"semantic": 0.8},
        importance=0.9,
        created_at=now,
        updated_at=now,
        tags=["serde"],
        context={"lang": "en"},
    )
    data = serialize_record(r)
    r2 = deserialize_record(data, MemoryRecord)
    assert r2.memory_id == r.memory_id
    assert r2.content == r.content
    assert r2.layer == r.layer
    assert r2.types == r.types
    assert r2.type_weights == r.type_weights
    assert r2.importance == r.importance
    assert r2.created_at == r.created_at
    assert r2.updated_at == r.updated_at
    assert r2.tags == r.tags
    assert r2.context == r.context


def test_serialize_datetime_to_iso():
    """serialize_record should convert datetime to ISO strings."""
    now = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    r = MemoryRecord(content="dt test", created_at=now, event_time=now)
    data = serialize_record(r)
    assert isinstance(data["created_at"], str)
    assert "2025-06-15" in data["created_at"]
    assert isinstance(data["event_time"], str)


def test_deserialize_iso_to_datetime():
    """deserialize_record should convert ISO strings back to datetime."""
    data = {
        "memory_id": "test-dt",
        "content": "deser dt test",
        "layer": "working",
        "types": [],
        "type_weights": {},
        "lifecycle": "recorded",
        "content_hash": "",
        "content_size_bytes": 10,
        "summary": None,
        "importance": 0.5,
        "strength": 0.5,
        "half_life_hours": 168.0,
        "attention_weight": 0.5,
        "access_count": 0,
        "session_id": "",
        "owner_id": "",
        "source": "user_input",
        "tags": [],
        "context": {},
        "related_memories": [],
        "consolidated_from": [],
        "consolidated_to": None,
        "metadata": {},
        "affective_valence": None,
        "affective_arousal": None,
        "event_time": "2025-06-15T12:00:00+00:00",
        "created_at": "2025-06-15T12:00:00+00:00",
        "updated_at": "2025-06-15T12:00:00+00:00",
        "last_accessed_at": None,
        "decayed_at": None,
        "embedding": None,
        "embedding_model": None,
        "version": 1,
    }
    r = deserialize_record(data, MemoryRecord)
    from datetime import datetime, timezone
    assert isinstance(r.created_at, datetime)
    assert r.created_at.year == 2025
    assert r.created_at.month == 6
    assert r.created_at.day == 15
    assert r.created_at.tzinfo is not None


def test_serialize_record_none_datetime():
    """serialize_record should handle None datetime fields."""
    r = MemoryRecord(content="no dates", event_time=None, decayed_at=None)
    data = serialize_record(r)
    assert data["event_time"] is None
    assert data["decayed_at"] is None
