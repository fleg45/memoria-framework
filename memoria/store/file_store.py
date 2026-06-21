import asyncio
import json
import os
from datetime import datetime, timezone

from memoria.config import FileStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class FileStore(AbstractMemoryStore):
    """L4 档案存储引擎，JSONL 追加写，按 YYYY/MM/DD 分区。

    只追加不修改（append-only）。update 通过追加新版本实现。
    按时间范围扫描文件进行查询。
    """

    def __init__(self, config: FileStoreConfig | None = None):
        self.config = config or FileStoreConfig()
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def _file_path(self, layer: str, dt: datetime) -> str:
        return os.path.join(
            self.config.base_dir, layer,
            dt.strftime("%Y"), dt.strftime("%m"), f"{dt.strftime('%d')}.jsonl",
        )

    def _ensure_dir(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    async def insert(self, record: MemoryRecord) -> str:
        async with self._lock:
            if record.content_hash:
                existing = await self._find_by_hash(record.content_hash, record.layer)
                if existing:
                    return existing
            now = datetime.now(timezone.utc)
            filepath = self._file_path(record.layer, now)
            self._ensure_dir(filepath)
            data = record.to_dict()
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        return [await self.insert(r) for r in records]

    async def update(self, record: MemoryRecord) -> bool:
        record.version += 1
        record.updated_at = datetime.now(timezone.utc)
        await self.insert(record)
        return True

    async def get(self, memory_id: str) -> MemoryRecord | None:
        all_records = await self._scan_all(layer=None, reverse=True)
        for r in all_records:
            if r.memory_id == memory_id:
                return r
        return None

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        all_records = await self._scan_all(layer=None, reverse=True)
        found = {}
        for r in all_records:
            if r.memory_id in memory_ids and r.memory_id not in found:
                found[r.memory_id] = r
            if len(found) >= len(memory_ids):
                break
        return [found[mid] for mid in memory_ids if mid in found]

    async def delete(self, memory_id: str) -> bool:
        record = MemoryRecord(
            memory_id=memory_id, layer="archive",
            lifecycle="purged", content=None,
        )
        await self.insert(record)
        return True

    async def delete_batch(self, memory_ids: list[str]) -> int:
        count = 0
        for mid in memory_ids:
            if await self.delete(mid):
                count += 1
        return count

    async def count(self, filters: dict | None = None) -> int:
        records = await self._scan_all(layer=None, filters=filters)
        return len(records)

    async def size_bytes(self) -> int:
        records = await self._scan_all(layer=None)
        return sum(r.content_size_bytes for r in records)

    async def list_all(self, limit: int = 100, offset: int = 0,
                       filters: dict | None = None) -> list[MemoryRecord]:
        records = await self._scan_all(layer=None, filters=filters)
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records[offset:offset + limit]

    async def _find_by_hash(self, content_hash: str, layer: str) -> str | None:
        records = await self._scan_all(layer=layer)
        for r in records:
            if r.content_hash == content_hash:
                return r.memory_id
        return None

    async def _scan_all(self, layer: str | None = None,
                        filters: dict | None = None,
                        reverse: bool = False) -> list[MemoryRecord]:
        raw: list[MemoryRecord] = []
        base = self.config.base_dir
        if not os.path.isdir(base):
            return raw

        layers = [layer] if layer else os.listdir(base)
        for lname in layers:
            layer_dir = os.path.join(base, lname)
            if not os.path.isdir(layer_dir):
                continue
            for root, _, files in os.walk(layer_dir):
                for fn in sorted(files, reverse=reverse):
                    if not fn.endswith(".jsonl"):
                        continue
                    fpath = os.path.join(root, fn)
                    try:
                        loop = asyncio.get_running_loop()
                        lines = await loop.run_in_executor(
                            None, self._read_lines, fpath,
                        )
                        for data in lines:
                            record = MemoryRecord.from_dict(data)
                            raw.append(record)
                    except Exception:
                        continue

        seen: dict[str, MemoryRecord] = {}
        for r in raw:
            if r.memory_id not in seen or r.version > seen[r.memory_id].version:
                seen[r.memory_id] = r

        results = []
        for r in seen.values():
            if r.lifecycle == "purged":
                continue
            if filters and not self._match_filters(r, filters):
                continue
            results.append(r)
        return results

    @staticmethod
    def _read_lines(filepath: str) -> list[dict]:
        results = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return results

    @staticmethod
    def _match_filters(record: MemoryRecord, filters: dict) -> bool:
        for key, value in filters.items():
            actual = getattr(record, key, None)
            if isinstance(value, list):
                if isinstance(actual, list):
                    if not (set(value) & set(actual)):
                        return False
                elif actual not in value:
                    return False
            elif actual != value:
                return False
        return True
