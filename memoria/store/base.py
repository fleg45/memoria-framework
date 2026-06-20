from abc import ABC, abstractmethod

from memoria.record import MemoryRecord


class AbstractMemoryStore(ABC):
    """所有存储后端的抽象基类。

    每种存储实现（DictStore / MySQLStore / RedisStore / FileStore）
    必须实现本接口的全部方法。
    """

    @abstractmethod
    async def initialize(self) -> None:
        """初始化存储后端（建表 / 建连接 / 清空缓存等）。"""

    @abstractmethod
    async def close(self) -> None:
        """关闭存储后端，释放连接和资源。"""

    @abstractmethod
    async def insert(self, record: MemoryRecord) -> str:
        """插入一条记忆记录，返回 memory_id。

        通过 content_hash 实现幂等：相同内容重复插入不会产生重复记录。
        """

    @abstractmethod
    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        """批量插入记忆记录，返回 memory_id 列表。"""

    @abstractmethod
    async def update(self, record: MemoryRecord) -> bool:
        """按 memory_id 更新一条记录。

        使用乐观锁：version 字段不匹配时返回 False。
        """

    @abstractmethod
    async def get(self, memory_id: str) -> MemoryRecord | None:
        """按 memory_id 获取单条记录，不存在时返回 None。"""

    @abstractmethod
    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        """批量按 ID 获取记录。"""

    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """按 memory_id 删除一条记录，返回是否成功。"""

    @abstractmethod
    async def delete_batch(self, memory_ids: list[str]) -> int:
        """批量删除记录，返回实际删除数量。"""

    @abstractmethod
    async def count(self, filters: dict | None = None) -> int:
        """统计记录数量，支持按字段过滤。"""

    @abstractmethod
    async def size_bytes(self) -> int:
        """返回所有记录 content 的估算总字节数。"""

    @abstractmethod
    async def list_all(
        self,
        limit: int = 100,
        offset: int = 0,
        filters: dict | None = None,
    ) -> list[MemoryRecord]:
        """分页列出记录，支持过滤。maintenance 操作的核心数据源。"""
