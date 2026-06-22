"""Tests for MemoriaCheckpointSaver (LangGraph integration)."""
from __future__ import annotations

import pytest

from memoria.integrations.langgraph import MemoriaCheckpointSaver


@pytest.fixture
def saver():
    return MemoriaCheckpointSaver()


def _cfg(thread_id: str, checkpoint_ns: str = "", checkpoint_id: str | None = None):
    c: dict = {"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns}}
    if checkpoint_id:
        c["configurable"]["checkpoint_id"] = checkpoint_id
    return c


def _ckpt(cp_id: str = "cp-1", channel_values=None):
    return {
        "v": 1,
        "id": cp_id,
        "ts": "2026-01-01T00:00:00Z",
        "channel_values": channel_values or {},
        "channel_versions": {},
        "versions_seen": {},
        "updated_channels": None,
    }


def _meta(source="input", step=-1):
    return {"source": source, "step": step, "parents": {}}


# ── put + get_tuple ────────────────────────────────────────────────────

class TestPutAndGet:
    def test_put_and_retrieve_by_id(self, saver):
        config = _cfg("t1", "", "cp-1")
        saver.put(config, _ckpt("cp-1"), _meta(), {})
        tup = saver.get_tuple(config)
        assert tup is not None
        assert tup.checkpoint["id"] == "cp-1"

    def test_put_and_retrieve_latest(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-2"), _meta("loop", 0), {})
        tup = saver.get_tuple(_cfg("t1"))
        assert tup.checkpoint["id"] == "cp-2"

    def test_get_tuple_missing_thread(self, saver):
        assert saver.get_tuple(_cfg("nonexistent")) is None

    def test_get_tuple_missing_checkpoint_id(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        assert saver.get_tuple(_cfg("t1", checkpoint_id="cp-99")) is None

    def test_blob_loading(self, saver):
        config = _cfg("t1")
        ckpt = _ckpt("cp-1", {"messages": "hello"})
        ckpt["channel_versions"] = {"messages": 1}
        saver.put(config, ckpt, _meta(), {"messages": 1})
        tup = saver.get_tuple(config)
        assert tup.checkpoint["channel_values"] == {"messages": "hello"}

    def test_empty_blob(self, saver):
        config = _cfg("t1")
        ckpt = _ckpt("cp-1", {})
        saver.put(config, ckpt, _meta(), {"messages": 1})
        tup = saver.get_tuple(config)
        assert "messages" not in tup.checkpoint["channel_values"]

    def test_writes_persistence(self, saver):
        returned_cfg = saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put_writes(returned_cfg, [("messages", "write-value")], "task-1")
        tup = saver.get_tuple(_cfg("t1"))
        assert len(tup.pending_writes) == 1
        assert tup.pending_writes[0][1] == "messages"
        assert tup.pending_writes[0][2] == "write-value"

    def test_parent_config(self, saver):
        config = _cfg("t1")
        saver.put(config, _ckpt("cp-1"), _meta(), {})
        saver.put(
            {"configurable": {"thread_id": "t1", "checkpoint_ns": "", "checkpoint_id": "cp-1"}},
            _ckpt("cp-2"), _meta("loop", 0), {},
        )
        tup = saver.get_tuple(_cfg("t1"))
        assert tup.parent_config is not None
        assert tup.parent_config["configurable"]["checkpoint_id"] == "cp-1"


# ── put_writes ──────────────────────────────────────────────────────────

class TestPutWrites:
    def test_put_writes_basic(self, saver):
        returned_cfg = saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put_writes(returned_cfg, [("ch1", "a"), ("ch2", "b")], "task-1")
        tup = saver.get_tuple(_cfg("t1"))
        assert len(tup.pending_writes) == 2

    def test_put_writes_no_duplicate_keys(self, saver):
        returned_cfg = saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put_writes(returned_cfg, [("messages", "a")], "task-1")
        saver.put_writes(returned_cfg, [("messages", "b")], "task-1")
        tup = saver.get_tuple(_cfg("t1"))
        assert len(tup.pending_writes) == 1

    def test_put_writes_multiple_tasks(self, saver):
        returned_cfg = saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put_writes(returned_cfg, [("messages", "a")], "task-1")
        saver.put_writes(returned_cfg, [("messages", "b")], "task-2")
        tup = saver.get_tuple(_cfg("t1"))
        assert len(tup.pending_writes) == 2


# ── list ────────────────────────────────────────────────────────────────

class TestList:
    def test_list_all_for_thread(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-2"), _meta("loop", 0), {})
        results = list(saver.list(_cfg("t1")))
        assert len(results) == 2
        assert results[0].checkpoint["id"] == "cp-2"  # newest first

    def test_list_with_limit(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-2"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-3"), _meta(), {})
        results = list(saver.list(_cfg("t1"), limit=2))
        assert len(results) == 2

    def test_list_with_before(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-001"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-002"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-003"), _meta(), {})
        results = list(saver.list(
            _cfg("t1"),
            before=_cfg("t1", checkpoint_id="cp-003"),
        ))
        ids = [r.checkpoint["id"] for r in results]
        assert "cp-003" not in ids

    def test_list_with_metadata_filter(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta("input", -1), {})
        saver.put(_cfg("t1"), _ckpt("cp-2"), _meta("loop", 0), {})
        results = list(saver.list(_cfg("t1"), filter={"source": "input"}))
        assert len(results) == 1
        assert results[0].checkpoint["id"] == "cp-1"

    def test_list_with_checkpoint_id_config(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t1"), _ckpt("cp-2"), _meta(), {})
        results = list(saver.list(_cfg("t1", checkpoint_id="cp-1")))
        assert len(results) == 1
        assert results[0].checkpoint["id"] == "cp-1"

    def test_list_namespace_isolation(self, saver):
        saver.put(_cfg("t1", "ns-a"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t1", "ns-b"), _ckpt("cp-2"), _meta(), {})
        results = list(saver.list(_cfg("t1", "ns-a")))
        assert len(results) == 1
        assert results[0].checkpoint["id"] == "cp-1"

    def test_list_without_config_returns_all_threads(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put(_cfg("t2"), _ckpt("cp-a"), _meta(), {})
        results = list(saver.list(None))
        assert len(results) == 2


# ── delete_thread ───────────────────────────────────────────────────────

class TestDeleteThread:
    def test_delete_removes_checkpoints(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.delete_thread("t1")
        assert saver.get_tuple(_cfg("t1")) is None

    def test_delete_removes_writes(self, saver):
        returned_cfg = saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.put_writes(returned_cfg, [("ch", "val")], "task-1")
        saver.delete_thread("t1")
        assert saver.get_tuple(_cfg("t1")) is None

    def test_delete_removes_blobs(self, saver):
        config = _cfg("t1")
        ckpt = _ckpt("cp-1", {"messages": "hello"})
        saver.put(config, ckpt, _meta(), {"messages": 1})
        saver.delete_thread("t1")
        assert saver.get_tuple(config) is None

    def test_delete_nonexistent_thread_no_error(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        saver.delete_thread("nonexistent")
        # Existing thread t1 must survive deletion of unrelated thread
        assert saver.get_tuple(_cfg("t1")) is not None

    def test_adelete_thread(self, saver):
        saver.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
        import asyncio
        asyncio.run(saver.adelete_thread("t1"))
        assert saver.get_tuple(_cfg("t1")) is None


# ── get_next_version ────────────────────────────────────────────────────

class TestGetNextVersion:
    def test_first_version(self, saver):
        v = saver.get_next_version(None, None)
        assert int(v.split(".")[0]) == 1

    def test_increment(self, saver):
        v1 = saver.get_next_version(None, None)
        v2 = saver.get_next_version(v1, None)
        v2_num = int(v2.split(".")[0])
        v1_num = int(v1.split(".")[0])
        assert v2_num > v1_num

    def test_int_current(self, saver):
        v = saver.get_next_version(5, None)
        assert int(v.split(".")[0]) == 6


# ── async methods ───────────────────────────────────────────────────────

class TestAsync:
    def test_aput(self, saver):
        import asyncio

        async def go():
            return await saver.aput(_cfg("t1"), _ckpt("cp-1"), _meta(), {})

        config = asyncio.run(go())
        assert config["configurable"]["checkpoint_id"] == "cp-1"

    def test_aput_writes(self, saver):
        import asyncio

        async def go():
            cfg = await saver.aput(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
            await saver.aput_writes(cfg, [("ch", "val")], "task-1")
            tup = await saver.aget_tuple(_cfg("t1"))
            return tup

        tup = asyncio.run(go())
        assert len(tup.pending_writes) == 1


# ── persist / load ──────────────────────────────────────────────────────

class TestPersist:
    def test_persist_without_manager_returns_zero(self, saver):
        import asyncio
        count = asyncio.run(saver.persist_to_memoria("t1"))
        assert count == 0

    def test_load_without_manager_returns_zero(self, saver):
        import asyncio
        count = asyncio.run(saver.load_from_memoria("t1"))
        assert count == 0


# ── context manager ─────────────────────────────────────────────────────

class TestContextManager:
    def test_sync_context_manager(self):
        with MemoriaCheckpointSaver() as s:
            s.put(_cfg("t1"), _ckpt("cp-1"), _meta(), {})
            assert s.get_tuple(_cfg("t1")) is not None

    def test_async_context_manager(self):
        import asyncio

        async def go():
            async with MemoriaCheckpointSaver() as s:
                await s.aput(_cfg("t1"), _ckpt("cp-a"), _meta(), {})
                tup = await s.aget_tuple(_cfg("t1"))
                assert tup is not None

        asyncio.run(go())
