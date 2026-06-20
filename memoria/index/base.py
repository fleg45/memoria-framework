from abc import ABC, abstractmethod
from typing import Any

from memoria.record import MemoryRecord


class AbstractMemoryIndex(ABC):
    """所有检索引擎的抽象基类。

    一个 Store 可以有多个 Index（如 keyword + temporal），
    各自提供不同的检索策略，最终通过 RRF 融合排序。
    """

    @abstractmethod
    async def index(self, record: MemoryRecord) -> None:
        """将一条记忆记录加入本索引。"""

    @abstractmethod
    async def deindex(self, memory_id: str) -> None:
        """从本索引中移除一条记忆记录。"""

    @abstractmethod
    async def search(
        self,
        query: Any,
        filters: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[tuple[str, float]]:
        """检索记忆。

        Args:
            query: 查询内容（关键词索引用 str，时序索引用 datetime/tuple）。
            filters: 可选的字段过滤条件。
            limit: 返回结果数量上限。
            offset: 跳过的结果数。

        Returns:
            [(memory_id, relevance_score), ...] 按得分降序排列。
        """

    @abstractmethod
    async def clear(self) -> None:
        """清空索引中的所有条目。"""
