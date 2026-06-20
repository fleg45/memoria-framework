import pytest
from datetime import datetime, timezone
from memoria.record import MemoryRecord
from memoria.utils.hashing import hash_content


def test_default_creation():
    r = MemoryRecord(content="hello")
    assert r.memory_id
    assert len(r.memory_id) == 36
    assert r.layer == "working"
    assert r.lifecycle == "recorded"
    assert r.content == "hello"
    assert r.importance == 0.5
    assert r.strength == 0.5
    assert r.version == 1


def test_custom_fields():
    r = MemoryRecord(
        content="test",
        layer="long_term",
        types=["semantic", "social"],
        importance=0.8,
        session_id="s1",
        owner_id="u1",
    )
    assert r.layer == "long_term"
    assert r.types == ["semantic", "social"]
    assert r.importance == 0.8
    assert r.session_id == "s1"


def test_content_hash():
    r = MemoryRecord(content="hello")
    r.content_hash = hash_content(r.content)
    assert len(r.content_hash) == 64
    assert hash_content("hello") == hash_content("hello")
    assert hash_content("hello") != hash_content("world")


def test_round_trip():
    r = MemoryRecord(
        content="测试",
        layer="long_term",
        types=["episodic"],
        importance=0.9,
        context={"key": "value"},
        tags=["tag1"],
    )
    d = r.to_dict()
    r2 = MemoryRecord.from_dict(d)
    assert r2.memory_id == r.memory_id
    assert r2.content == "测试"
    assert r2.layer == "long_term"
    assert r2.types == ["episodic"]
    assert r2.importance == 0.9
    assert r2.context == {"key": "value"}
    assert r2.tags == ["tag1"]


def test_timestamps_utc_aware():
    r = MemoryRecord()
    assert r.created_at.tzinfo == timezone.utc
    assert r.updated_at.tzinfo == timezone.utc


def test_to_dict_datetime_format():
    r = MemoryRecord(content="x")
    d = r.to_dict()
    assert isinstance(d["created_at"], str)
    assert "T" in d["created_at"]
