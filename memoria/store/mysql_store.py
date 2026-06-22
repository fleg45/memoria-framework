import json
from datetime import datetime, timezone

import aiomysql

from memoria.config import MySQLStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


def _now() -> str:
    """返回当前 UTC 时间的 ISO 8601 字符串。"""
    return datetime.now(timezone.utc).isoformat()


class MySQLStore(AbstractMemoryStore):
    """基于 MySQL 的存储引擎，适用于 L2（短期记忆）和 L3（长期记忆）层。

    使用 aiomysql 连接池进行异步操作，InnoDB 引擎保证事务安全，
    content_hash 唯一索引保证幂等插入，version 字段实现乐观锁更新。
    复杂字段（types / tags / context 等）使用 MySQL 原生 JSON 列存储。
    """

    def __init__(self, config: MySQLStoreConfig | None = None):
        self.config = config or MySQLStoreConfig()
        self._pool: aiomysql.Pool | None = None
        self._table = f"{self.config.table_prefix}memories"
        self._ddl_executed = False

    async def _ensure_ddl(self) -> None:
        """确保表和索引存在（仅首次调用时执行 DDL）。"""
        if self._ddl_executed:
            return
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"SELECT 1 FROM information_schema.tables "
                    f"WHERE table_schema = %s AND table_name = %s",
                    (self.config.database, self._table),
                )
                exists = await cur.fetchone()
                if exists:
                    self._ddl_executed = True
                    return
                await cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self._table} (
                        memory_id VARCHAR(36) PRIMARY KEY,
                        layer VARCHAR(32) NOT NULL DEFAULT 'working',
                        types JSON NOT NULL,
                        type_weights JSON NOT NULL,
                        lifecycle VARCHAR(32) NOT NULL DEFAULT 'recorded',
                        content JSON,
                        content_hash VARCHAR(64) NOT NULL DEFAULT '',
                        content_size_bytes INT NOT NULL DEFAULT 0,
                        summary TEXT,
                        importance DOUBLE NOT NULL DEFAULT 0.5,
                        strength DOUBLE NOT NULL DEFAULT 0.5,
                        half_life_hours DOUBLE NOT NULL DEFAULT 168.0,
                        attention_weight DOUBLE NOT NULL DEFAULT 0.5,
                        affective_valence DOUBLE,
                        affective_arousal DOUBLE,
                        event_time VARCHAR(64),
                        created_at VARCHAR(64) NOT NULL,
                        updated_at VARCHAR(64) NOT NULL,
                        last_accessed_at VARCHAR(64),
                        access_count INT NOT NULL DEFAULT 0,
                        decayed_at VARCHAR(64),
                        session_id VARCHAR(128) NOT NULL DEFAULT '',
                        owner_id VARCHAR(128) NOT NULL DEFAULT '',
                        source VARCHAR(64) NOT NULL DEFAULT 'user_input',
                        tags JSON NOT NULL,
                        context JSON NOT NULL,
                        related_memories JSON NOT NULL,
                        consolidated_from JSON NOT NULL,
                        consolidated_to VARCHAR(36),
                        embedding JSON,
                        embedding_model VARCHAR(128),
                        metadata JSON NOT NULL,
                        version INT NOT NULL DEFAULT 1,
                        INDEX idx_{self.config.table_prefix}content_hash (content_hash),
                        INDEX idx_{self.config.table_prefix}session (session_id),
                        INDEX idx_{self.config.table_prefix}owner (owner_id),
                        INDEX idx_{self.config.table_prefix}lifecycle (lifecycle),
                        INDEX idx_{self.config.table_prefix}layer_lifecycle (layer, lifecycle)
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """)
            await conn.commit()
        self._ddl_executed = True

    async def initialize(self) -> None:
        """创建 aiomysql 连接池并初始化数据库结构。"""
        self._pool = await aiomysql.create_pool(
            host=self.config.host,
            port=self.config.port,
            db=self.config.database,
            user=self.config.user,
            password=self.config.password,
            minsize=self.config.pool_min_size,
            maxsize=self.config.pool_max_size,
            charset="utf8mb4",
            autocommit=False,
        )
        await self._ensure_ddl()

    async def close(self) -> None:
        """关闭连接池。"""
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None
            self._ddl_executed = False

    async def insert(self, record: MemoryRecord) -> str:
        """插入一条记忆记录。

        先通过 content_hash 查重，相同内容直接返回已有 memory_id（幂等）。
        """
        if record.content_hash and record.content_hash.strip():
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        f"SELECT memory_id FROM {self._table} WHERE content_hash = %s",
                        (record.content_hash,),
                    )
                    row = await cur.fetchone()
                    if row:
                        return row[0]

        row = self._record_to_row(record)
        columns = ", ".join(row.keys())
        placeholders = ", ".join("%s" for _ in row)
        values = list(row.values())
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"INSERT IGNORE INTO {self._table} ({columns}) VALUES ({placeholders})",
                    values,
                )
                await conn.commit()
        return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        """批量插入，逐条调用 insert()。"""
        ids = []
        for r in records:
            mid = await self.insert(r)
            ids.append(mid)
        return ids

    async def update(self, record: MemoryRecord) -> bool:
        """乐观锁更新。先查询当前版本，不匹配返回 False，匹配则 version+1 写入。"""
        existing = await self.get(record.memory_id)
        if existing is None:
            return False
        if existing.version != record.version:
            return False
        record.version += 1
        record.updated_at = datetime.now(timezone.utc)
        row = self._record_to_row(record)
        del row["memory_id"]
        set_clause = ", ".join(f"{k} = %s" for k in row)
        values = list(row.values()) + [record.memory_id]
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"UPDATE {self._table} SET {set_clause} WHERE memory_id = %s",
                    values,
                )
                await conn.commit()
        return True

    async def update_batch(self, records: list[MemoryRecord]) -> int:
        """批量更新记忆记录，单事务提交，减少连接开销。

        跳过乐观锁检查（调用方保证一致性，如 maintenance 流程）。
        返回成功更新的记录数。
        """
        if not records:
            return 0
        now = datetime.now(timezone.utc)
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                count = 0
                for record in records:
                    record.version += 1
                    record.updated_at = now
                    row = self._record_to_row(record)
                    del row["memory_id"]
                    set_clause = ", ".join(f"{k} = %s" for k in row)
                    values = list(row.values()) + [record.memory_id]
                    await cur.execute(
                        f"UPDATE {self._table} SET {set_clause} WHERE memory_id = %s",
                        values,
                    )
                    count += 1
                await conn.commit()
        return count

    async def get(self, memory_id: str) -> MemoryRecord | None:
        """按 ID 获取单条记录，不存在返回 None。"""
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"SELECT * FROM {self._table} WHERE memory_id = %s", (memory_id,)
                )
                row = await cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        """批量按 ID 获取记录，空列表直接返回 []。"""
        if not memory_ids:
            return []
        placeholders = ", ".join("%s" for _ in memory_ids)
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"SELECT * FROM {self._table} WHERE memory_id IN ({placeholders})",
                    memory_ids,
                )
                rows = await cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    async def delete(self, memory_id: str) -> bool:
        """按 ID 删除记录，返回是否成功。"""
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"DELETE FROM {self._table} WHERE memory_id = %s", (memory_id,)
                )
                affected = cur.rowcount
                await conn.commit()
        return affected > 0

    async def delete_batch(self, memory_ids: list[str]) -> int:
        """批量删除，返回实际删除数量。"""
        if not memory_ids:
            return 0
        placeholders = ", ".join("%s" for _ in memory_ids)
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"DELETE FROM {self._table} WHERE memory_id IN ({placeholders})",
                    memory_ids,
                )
                affected = cur.rowcount
                await conn.commit()
        return affected

    async def count(self, filters: dict | None = None) -> int:
        """统计记录数量。

        Args:
            filters: 可选过滤条件，如 {'session_id': 's1'} 或
                     {'lifecycle': ['recorded', 'activated']}。
        """
        query, params = self._build_query("SELECT COUNT(*)", filters)
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                row = await cur.fetchone()
        return row[0]

    async def size_bytes(self) -> int:
        """返回所有记录 content_size_bytes 的总和。"""
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"SELECT COALESCE(SUM(content_size_bytes), 0) FROM {self._table}"
                )
                row = await cur.fetchone()
        return row[0]

    async def list_all(
        self,
        limit: int = 100,
        offset: int = 0,
        filters: dict | None = None,
    ) -> list[MemoryRecord]:
        """分页列出记录，按 created_at 降序排列。

        Args:
            limit: 每页最大条数。
            offset: 跳过的记录数。
            filters: 可选的字段过滤条件。
        """
        query, params = self._build_query("SELECT *", filters)
        query += " ORDER BY created_at DESC LIMIT %s OFFSET %s"
        params = list(params) + [limit, offset]
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                rows = await cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    # ── 内部方法 ──

    def _record_to_row(self, record: MemoryRecord) -> dict:
        """将 MemoryRecord 转换为 MySQL 行数据 dict。

        JSON 列字段序列化为 JSON 字符串，datetime 已由 to_dict() 转为 ISO 字符串。
        """
        d = record.to_dict()
        # content 列是 MySQL JSON 类型，需要用 json.dumps 编码
        d["content"] = json.dumps(d.get("content"), ensure_ascii=False)
        for key in ("types", "tags", "related_memories", "consolidated_from"):
            d[key] = json.dumps(d.get(key, []), ensure_ascii=False)
        for key in ("context", "metadata", "type_weights"):
            d[key] = json.dumps(d.get(key, {}), ensure_ascii=False)
        if d.get("embedding") is not None:
            d["embedding"] = json.dumps(d["embedding"])
        return d

    def _row_to_record(self, row: tuple) -> MemoryRecord:
        """将 MySQL 行 tuple 转换为 MemoryRecord 对象。

        JSON 字符串字段反序列化为 list/dict，ISO 字符串由 from_dict() 转为 datetime。
        """
        col_names = [
            "memory_id", "layer", "types", "type_weights", "lifecycle", "content",
            "content_hash", "content_size_bytes", "summary", "importance", "strength",
            "half_life_hours", "attention_weight", "affective_valence", "affective_arousal",
            "event_time", "created_at", "updated_at", "last_accessed_at", "access_count",
            "decayed_at", "session_id", "owner_id", "source", "tags", "context",
            "related_memories", "consolidated_from", "consolidated_to", "embedding",
            "embedding_model", "metadata", "version",
        ]
        d = dict(zip(col_names, row))
        for key in ("types", "tags", "related_memories", "consolidated_from"):
            raw = d.get(key)
            if isinstance(raw, str):
                d[key] = json.loads(raw) if raw else []
            elif raw is None:
                d[key] = []
        for key in ("context", "metadata", "type_weights"):
            raw = d.get(key)
            if isinstance(raw, str):
                d[key] = json.loads(raw) if raw else {}
            elif raw is None:
                d[key] = {}
        for key in ("content",):
            raw = d.get(key)
            if isinstance(raw, str):
                try:
                    d[key] = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    d[key] = raw
        if d.get("embedding"):
            raw = d["embedding"]
            if isinstance(raw, str):
                d["embedding"] = json.loads(raw)
        return MemoryRecord.from_dict(d)

    def _build_query(self, select_clause: str, filters: dict | None = None):
        """动态构建 SELECT 查询及参数。

        Args:
            select_clause: SELECT 子句，如 "SELECT COUNT(*)" 或 "SELECT *"。
            filters: 可选的 WHERE 条件。

        Returns:
            (query_string, params_tuple) 元组。
        """
        query = f"{select_clause} FROM {self._table}"
        params: list = []
        if filters:
            conditions = []
            for key, value in filters.items():
                if isinstance(value, list):
                    placeholders = ", ".join("%s" for _ in value)
                    conditions.append(f"{key} IN ({placeholders})")
                    params.extend(value)
                else:
                    conditions.append(f"{key} = %s")
                    params.append(value)
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
        return query, tuple(params)
