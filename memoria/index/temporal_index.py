import bisect
import time
from datetime import datetime

from memoria.index.base import AbstractMemoryIndex
from memoria.record import MemoryRecord


class TemporalIndex(AbstractMemoryIndex):
    """基于时间排序的检索引擎。

    内部使用 bisect 维护按时间戳升序排列的列表，
    支持时间范围查询和基于 recency 的得分排序。
    """

    def __init__(self):
        self._entries: list[tuple[float, str]] = []
        """按 timestamp 升序的 (timestamp, memory_id) 列表"""

        self._records: dict[str, MemoryRecord] = {}
        """memory_id → MemoryRecord，用于过滤时访问完整字段"""

    async def index(self, record: MemoryRecord) -> None:
        """将记忆加入时序索引，按 event_time 或 created_at 排序。"""
        self._remove(record.memory_id)
        ts = self._get_timestamp(record)
        bisect.insort(self._entries, (ts, record.memory_id))
        self._records[record.memory_id] = record

    async def deindex(self, memory_id: str) -> None:
        """从时序索引中移除指定记忆。"""
        self._remove(memory_id)

    def _remove(self, memory_id: str) -> None:
        """内部同步方法：从排序列表和记录字典中移除。"""
        record = self._records.pop(memory_id, None)
        if record is None:
            return
        ts = self._get_timestamp(record)
        idx = bisect.bisect_left(self._entries, (ts, memory_id))
        if idx < len(self._entries) and self._entries[idx][1] == memory_id:
            self._entries.pop(idx)

    async def search(
        self,
        query: datetime | tuple[datetime, datetime] | None = None,
        filters: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[tuple[str, float]]:
        """按时间检索记忆。

        Args:
            query: None → 返回全部按 recency 排序；
                   datetime → 返回该时间点附近的记忆；
                   (start, end) → 返回时间范围内的记忆。
            filters: 可选的字段过滤条件。
            limit: 返回结果数上限。
            offset: 跳过的结果数。

        Returns:
            [(memory_id, recency_score), ...]，越新的记忆得分越高。
        """
        if len(self._entries) == 0:
            return []

        candidates: list[tuple[float, str]] = []

        if isinstance(query, tuple) and len(query) == 2:
            start, end = query
            if start is None:
                lo = 0
            else:
                start_ts = start.timestamp() if isinstance(start, datetime) else start
                lo = bisect.bisect_left(self._entries, (start_ts, ""))
            if end is None:
                hi = len(self._entries)
            else:
                end_ts = end.timestamp() if isinstance(end, datetime) else end
                hi = bisect.bisect_right(self._entries, (end_ts, "~"))
            candidates = self._entries[lo:hi]
        else:
            candidates = list(self._entries)

        if filters:
            candidates = [
                (ts, mid) for ts, mid in candidates
                if self._match_filters(self._records.get(mid), filters)
            ]

        # 按 recency 计分：越新得分越高，1 天差 ≈ 0.5 分衰减
        now = time.time()
        scored: list[tuple[str, float]] = []
        for ts, mid in candidates:
            recency_score = 1.0 / (1.0 + max(0, now - ts) / 86400.0)
            scored.append((mid, recency_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[offset : offset + limit]

    async def clear(self) -> None:
        """清空全部时序数据。"""
        self._entries.clear()
        self._records.clear()

    # ── 内部方法 ──

    @staticmethod
    def _get_timestamp(record: MemoryRecord) -> float:
        """提取记忆的时间戳：优先使用 event_time，否则用 created_at。"""
        dt = record.event_time or record.created_at
        return dt.timestamp()

    @staticmethod
    def _match_filters(record: MemoryRecord | None, filters: dict) -> bool:
        """检查 MemoryRecord 是否匹配过滤条件。"""
        if record is None:
            return False
        for key, value in filters.items():
            actual = getattr(record, key, None)
            if isinstance(value, list):
                if isinstance(actual, list):
                    if not set(value) & set(actual):
                        return False
                elif actual not in value:
                    return False
            elif actual != value:
                return False
        return True
