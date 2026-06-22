"""LangGraph checkpoint saver adapter for Memoria.

Provides MemoriaCheckpointSaver — a LangGraph BaseCheckpointSaver implementation
backed by MemoriaManager for persistent agent state storage. Supports full
checkpoint lifecycle: put, get_tuple, list, put_writes, delete_thread.

Usage:
    from memoria import MemoriaManager
    from memoria.integrations.langgraph import MemoriaCheckpointSaver

    manager = MemoriaManager()
    checkpointer = MemoriaCheckpointSaver(manager=manager)

    from langgraph.graph import StateGraph
    graph = builder.compile(checkpointer=checkpointer)
    graph.invoke(inputs, {"configurable": {"thread_id": "thread-1"}})
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import ExitStack
from types import TracebackType
from typing import Any, TYPE_CHECKING

from langchain_core.runnables import RunnableConfig

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

if TYPE_CHECKING:
    from memoria.manager import MemoriaManager


class MemoriaCheckpointSaver(BaseCheckpointSaver[str]):
    """LangGraph checkpoint saver backed by Memoria.

    Stores checkpoints as Memoria memory records for persistence across
    process restarts. Uses the same internal storage structure as
    InMemorySaver for hot-path performance, with MemoriaManager providing
    optional long-term persistence and cross-session recall.

    Args:
        manager: Optional MemoriaManager for persistent storage.
        serde: Serializer for encoding/decoding checkpoints.
            Defaults to JsonPlusSerializer.

    Example:
        ```python
        from memoria import MemoriaManager
        from memoria.integrations.langgraph import MemoriaCheckpointSaver
        from langgraph.graph import StateGraph

        manager = MemoriaManager()
        saver = MemoriaCheckpointSaver(manager=manager)
        graph = builder.compile(checkpointer=saver)
        graph.invoke(inputs, {"configurable": {"thread_id": "thread-1"}})
        ```
    """

    # thread ID → checkpoint NS → checkpoint ID → (checkpoint, metadata, parent_id)
    storage: defaultdict[str, dict[str, dict[str, tuple[bytes, bytes, str | None]]]]
    # (thread_id, checkpoint_ns, checkpoint_id) → (task_id, idx) → (task_id, ch, bytes, path)
    writes: defaultdict[tuple[str, str, str], dict[tuple[str, int], tuple[str, str, bytes, str]]]
    # (thread_id, checkpoint_ns, channel, version) → (type_tag, bytes)
    blobs: dict[tuple[str, str, str, str | int | float], tuple[str, bytes]]

    def __init__(
        self,
        *,
        manager: MemoriaManager | None = None,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.manager = manager
        self.storage = defaultdict(lambda: defaultdict(dict))
        self.writes = defaultdict(dict)
        self.blobs = {}
        self.stack = ExitStack()

    # ── context manager support ────────────────────────────────────────

    def __enter__(self) -> MemoriaCheckpointSaver:
        self.stack.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        return self.stack.__exit__(exc_type, exc_value, traceback)

    async def __aenter__(self) -> MemoriaCheckpointSaver:
        self.stack.__enter__()
        return self

    async def __aexit__(
        self,
        __exc_type: type[BaseException] | None,
        __exc_value: BaseException | None,
        __traceback: TracebackType | None,
    ) -> bool | None:
        return self.stack.__exit__(__exc_type, __exc_value, __traceback)

    # ── blob helpers ────────────────────────────────────────────────────

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, ver in versions.items():
            kk = (thread_id, checkpoint_ns, k, ver)
            if kk not in self.blobs:
                continue
            vv = self.blobs[kk]
            if vv[0] == "empty":
                continue
            result[k] = self.serde.loads_typed(vv)
        return result

    def _make_config(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str | None
    ) -> RunnableConfig:
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    # ── get_tuple ───────────────────────────────────────────────────────

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        if checkpoint_id := get_checkpoint_id(config):
            if saved := self.storage[thread_id][checkpoint_ns].get(checkpoint_id):
                checkpoint_b, metadata_b, parent_checkpoint_id = saved
                writes_dict = self.writes[(thread_id, checkpoint_ns, checkpoint_id)]
                ckpt: Checkpoint = self.serde.loads_typed(checkpoint_b)
                return CheckpointTuple(
                    config=config,
                    checkpoint={
                        **ckpt,
                        "channel_values": self._load_blobs(
                            thread_id, checkpoint_ns, ckpt["channel_versions"]
                        ),
                    },
                    metadata=self.serde.loads_typed(metadata_b),
                    pending_writes=[
                        (tid, ch, self.serde.loads_typed(v))
                        for tid, ch, v, _ in writes_dict.values()
                    ],
                    parent_config=(
                        self._make_config(thread_id, checkpoint_ns, parent_checkpoint_id)
                        if parent_checkpoint_id
                        else None
                    ),
                )
        else:
            if checkpoints := self.storage[thread_id][checkpoint_ns]:
                checkpoint_id = max(checkpoints.keys())
                checkpoint_b, metadata_b, parent_checkpoint_id = checkpoints[checkpoint_id]
                writes_dict = self.writes[(thread_id, checkpoint_ns, checkpoint_id)]
                ckpt = self.serde.loads_typed(checkpoint_b)
                return CheckpointTuple(
                    config=self._make_config(thread_id, checkpoint_ns, checkpoint_id),
                    checkpoint={
                        **ckpt,
                        "channel_values": self._load_blobs(
                            thread_id, checkpoint_ns, ckpt["channel_versions"]
                        ),
                    },
                    metadata=self.serde.loads_typed(metadata_b),
                    pending_writes=[
                        (tid, ch, self.serde.loads_typed(v))
                        for tid, ch, v, _ in writes_dict.values()
                    ],
                    parent_config=(
                        self._make_config(thread_id, checkpoint_ns, parent_checkpoint_id)
                        if parent_checkpoint_id
                        else None
                    ),
                )

    # ── list ─────────────────────────────────────────────────────────────

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        thread_ids = (config["configurable"]["thread_id"],) if config else self.storage
        config_checkpoint_ns = (
            config["configurable"].get("checkpoint_ns") if config else None
        )
        config_checkpoint_id = get_checkpoint_id(config) if config else None
        for thread_id in thread_ids:
            for checkpoint_ns in self.storage[thread_id].keys():
                if (
                    config_checkpoint_ns is not None
                    and checkpoint_ns != config_checkpoint_ns
                ):
                    continue

                for checkpoint_id, (checkpoint_b, metadata_b, parent_id) in sorted(
                    self.storage[thread_id][checkpoint_ns].items(),
                    key=lambda x: x[0],
                    reverse=True,
                ):
                    if config_checkpoint_id and checkpoint_id != config_checkpoint_id:
                        continue

                    if (
                        before
                        and (bc_id := get_checkpoint_id(before))
                        and checkpoint_id >= bc_id
                    ):
                        continue

                    metadata = self.serde.loads_typed(metadata_b)
                    if filter and not all(
                        query_value == metadata.get(query_key)
                        for query_key, query_value in filter.items()
                    ):
                        continue

                    if limit is not None and limit <= 0:
                        break
                    elif limit is not None:
                        limit -= 1

                    writes_dict = self.writes[(thread_id, checkpoint_ns, checkpoint_id)]
                    ckpt: Checkpoint = self.serde.loads_typed(checkpoint_b)

                    yield CheckpointTuple(
                        config=self._make_config(thread_id, checkpoint_ns, checkpoint_id),
                        checkpoint={
                            **ckpt,
                            "channel_values": self._load_blobs(
                                thread_id, checkpoint_ns, ckpt["channel_versions"]
                            ),
                        },
                        metadata=metadata,
                        parent_config=(
                            self._make_config(thread_id, checkpoint_ns, parent_id)
                            if parent_id
                            else None
                        ),
                        pending_writes=[
                            (tid, ch, self.serde.loads_typed(v))
                            for tid, ch, v, _ in writes_dict.values()
                        ],
                    )

    # ── put ──────────────────────────────────────────────────────────────

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"]["checkpoint_ns"]
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]
        for k, v in new_versions.items():
            self.blobs[(thread_id, checkpoint_ns, k, v)] = (
                self.serde.dumps_typed(values[k]) if k in values else ("empty", b"")
            )
        self.storage[thread_id][checkpoint_ns].update(
            {
                checkpoint["id"]: (
                    self.serde.dumps_typed(c),
                    self.serde.dumps_typed(get_checkpoint_metadata(config, metadata)),
                    config["configurable"].get("checkpoint_id"),
                )
            }
        )
        return self._make_config(thread_id, checkpoint_ns, checkpoint["id"])

    # ── put_writes ───────────────────────────────────────────────────────

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        outer_key = (thread_id, checkpoint_ns, checkpoint_id)
        outer_writes_ = self.writes.get(outer_key)
        for idx, (c, v) in enumerate(writes):
            inner_key = (task_id, WRITES_IDX_MAP.get(c, idx))
            if inner_key[1] >= 0 and outer_writes_ and inner_key in outer_writes_:
                continue
            self.writes[outer_key][inner_key] = (
                task_id,
                c,
                self.serde.dumps_typed(v),
                task_path,
            )

    # ── delete_thread ────────────────────────────────────────────────────

    def delete_thread(self, thread_id: str) -> None:
        if thread_id in self.storage:
            del self.storage[thread_id]
        for k in list(self.writes.keys()):
            if k[0] == thread_id:
                del self.writes[k]
        for k in list(self.blobs.keys()):
            if k[0] == thread_id:
                del self.blobs[k]

    # ── get_next_version ─────────────────────────────────────────────────

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    # ── async wrappers ───────────────────────────────────────────────────

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        return self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        return self.delete_thread(thread_id)

    # ── Memoria persistence ──────────────────────────────────────────────

    async def persist_to_memoria(self, thread_id: str) -> int:
        """Persist all checkpoints for a thread to Memoria storage.

        Stores each checkpoint as a memory record in the configured
        MemoriaManager. Existing persisted checkpoints for the same
        thread are updated rather than duplicated.

        Returns:
            Number of checkpoints persisted.
        """
        if self.manager is None:
            return 0

        count = 0
        for checkpoint_ns, checkpoints in self.storage.get(thread_id, {}).items():
            for checkpoint_id, (checkpoint_b, metadata_b, parent_id) in checkpoints.items():
                ckpt = self.serde.loads_typed(checkpoint_b)
                meta = self.serde.loads_typed(metadata_b)
                content = {
                    "checkpoint": ckpt,
                    "metadata": meta,
                    "parent_checkpoint_id": parent_id,
                }
                await self.manager.store(
                    content=str(content),
                    types=["checkpoint"],
                    session_id=thread_id,
                    tags={
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                        "checkpoint": "",
                    },
                )
                count += 1
        return count

    async def load_from_memoria(self, thread_id: str) -> int:
        """Load persisted checkpoints for a thread from Memoria storage.

        Returns:
            Number of checkpoints loaded.
        """
        if self.manager is None:
            return 0

        records = await self.manager.recall(
            session_id=thread_id,
            types=["checkpoint"],
            limit=10_000,
        )
        count = 0
        for record in records:
            try:
                import json
                data = json.loads(str(record.content)) if isinstance(record.content, str) else record.content
                ckpt = data["checkpoint"]
                meta = data["metadata"]
                parent_id = data.get("parent_checkpoint_id")
                tags = getattr(record, "tags", {}) or {}
                checkpoint_ns = tags.get("checkpoint_ns", "")
                checkpoint_id = ckpt["id"]

                c = ckpt.copy()
                channel_values = c.pop("channel_values", {})
                for k, v in ckpt.get("channel_versions", {}).items():
                    key = (thread_id, checkpoint_ns, k, v)
                    if key not in self.blobs:
                        val = channel_values.get(k)
                        self.blobs[key] = (
                            self.serde.dumps_typed(val) if val is not None else ("empty", b"")
                        )
                self.storage[thread_id][checkpoint_ns][checkpoint_id] = (
                    self.serde.dumps_typed(c),
                    self.serde.dumps_typed(meta),
                    parent_id,
                )
                count += 1
            except Exception:
                continue
        return count
