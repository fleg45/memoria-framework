from datetime import datetime, timezone

from memoria.config import RetentionPolicyConfig
from memoria.policy.base import AbstractMemoryPolicy
from memoria.record import MemoryRecord


class RetentionPolicy(AbstractMemoryPolicy):
    """保留策略：按规则自动归档或清除记忆。

    evaluate() 为单条记录无操作。
    evaluate_batch() 执行归档（L3→L4）、清除（物理删除）、全局容量控制。
    """

    def __init__(self, config: RetentionPolicyConfig | None = None,
                 stores: dict | None = None,
                 archive_store=None):
        self.config = config or RetentionPolicyConfig()
        self._stores = stores or {}  # All stores, keyed by layer name
        self._archive_store = archive_store  # L4 FileStore

    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        return record

    async def evaluate_batch(self, records: list[MemoryRecord]) -> list[MemoryRecord]:
        if not records:
            return records

        now = datetime.now(timezone.utc)

        # 1. Archive: move old records to archive store
        if self._archive_store and self.config.archive_after_hours:
            archive_seconds = self.config.archive_after_hours * 3600
            for r in records:
                if r.lifecycle in ("archived", "purged", "forgotten"):
                    continue
                age = (now - r.created_at).total_seconds()
                if age > archive_seconds:
                    archived = MemoryRecord(
                        memory_id=r.memory_id,
                        layer="archive",
                        types=r.types,
                        lifecycle="archived",
                        content=r.content,
                        content_hash=r.content_hash,
                        content_size_bytes=r.content_size_bytes,
                        summary=r.summary,
                        importance=r.importance,
                        strength=r.strength,
                        created_at=r.created_at,
                        updated_at=now,
                        session_id=r.session_id,
                        owner_id=r.owner_id,
                        source=r.source,
                        tags=r.tags,
                        context=r.context,
                        related_memories=r.related_memories,
                        consolidated_from=r.consolidated_from,
                        consolidated_to=r.consolidated_to,
                        metadata=r.metadata,
                    )
                    await self._archive_store.insert(archived)
                    r.lifecycle = "archived"
                    r.updated_at = now

        # 2. Purge: physical deletion of archived records
        if self._archive_store and self.config.purge_after_hours:
            purge_seconds = self.config.purge_after_hours * 3600
            for r in records:
                if r.lifecycle != "archived":
                    continue
                age = (now - r.created_at).total_seconds()
                if age > purge_seconds:
                    await self._archive_store.delete(r.memory_id)
                    r.lifecycle = "purged"

        # 3. Global capacity control
        if self.config.max_total_records or self.config.max_total_size_mb:
            await self._enforce_capacity(records)

        return records

    async def _enforce_capacity(self, records: list[MemoryRecord]) -> None:
        """按 strength 升序淘汰超量记忆。"""
        now = datetime.now(timezone.utc)
        all_records = []
        for store in self._stores.values():
            try:
                page = await store.list_all(limit=10000, offset=0)
                all_records.extend(page)
            except Exception:
                continue

        if self.config.max_total_records and len(all_records) > self.config.max_total_records:
            all_records.sort(key=lambda r: r.strength)
            to_remove = all_records[:len(all_records) - self.config.max_total_records]
            for r in to_remove:
                store = self._stores.get(r.layer)
                if store:
                    await store.delete(r.memory_id)
                    r.lifecycle = "purged"

        if self.config.max_total_size_mb:
            total_mb = sum(r.content_size_bytes for r in all_records) / (1024 * 1024)
            if total_mb > self.config.max_total_size_mb:
                all_records.sort(key=lambda r: r.strength)
                for r in all_records:
                    if total_mb <= self.config.max_total_size_mb:
                        break
                    store = self._stores.get(r.layer)
                    if store:
                        await store.delete(r.memory_id)
                        total_mb -= r.content_size_bytes / (1024 * 1024)
                        r.lifecycle = "purged"
