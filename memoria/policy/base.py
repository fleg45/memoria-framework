from abc import ABC, abstractmethod

from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class AbstractMemoryPolicy(ABC):
    """所有记忆演化策略的抽象基类。

    策略负责评估记忆状态变迁（衰减、遗忘、巩固等），
    每条记忆经 evaluate 后可能被修改 lifecycle、strength 等字段。
    """

    @abstractmethod
    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        """评估单条记忆，返回（可能被修改的）记录。

        Args:
            record: 待评估的记忆记录。

        Returns:
            评估后的记忆记录（可能修改了 lifecycle、strength 等字段）。
        """

    @abstractmethod
    async def evaluate_batch(
        self,
        records: list[MemoryRecord],
    ) -> list[MemoryRecord]:
        """批量评估多条记忆。

        与逐条 evaluate 相比，批量评估可利用全局统计信息
        （如同类型密度）实现干扰惩罚等机制。

        Args:
            records: 待评估的记忆记录列表。

        Returns:
            评估后的记忆记录列表。
        """
