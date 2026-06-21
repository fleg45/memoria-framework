import json
from datetime import datetime, timezone

from memoria.config import PostgresStoreConfig
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore


class PostgresStore(AbstractMemoryStore):
    """PostgreSQL 存储引擎，适用于 L2（短期记忆）和 L3（长期记忆）层。

    使用 asyncpg 异步驱动，JSONB 列存复杂字段，GIN 索引支持 JSON 内查询。
    """

    def __init__(self, config: PostgresStoreConfig | None = None):
        self.config = config or PostgresStoreConfig()
        self._pool = None
        self._table = f"{self.config.table_prefix}memories"

    async def initialize(self) -> None:
        try:
            import asyncpg
        except ImportError:
            raise ImportError(
                "asyncpg required for PostgresStore. pip install asyncpg"
            )
        self._pool = await asyncpg.create_pool(
            host=self.config.host,
            port=self.config.port,
            database=self.config.database,
            user=self.config.user,
            password=self.config.password,
            min_size=self.config.pool_min_size,
            max_size=self.config.pool_max_size,
        )
        async with self._pool.acquire() as conn:
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    memory_id TEXT PRIMARY KEY,
                    layer TEXT NOT NULL DEFAULT 'short_term',
                    types JSONB DEFAULT '[]',
                    type_weights JSONB DEFAULT '{{}}',
                    lifecycle TEXT NOT NULL DEFAULT 'recorded',
                    content JSONB,
                    content_hash TEXT,
                    content_size_bytes INTEGER DEFAULT 0,
                    summary TEXT,
                    importance REAL DEFAULT 0.5,
                    strength REAL DEFAULT 0.5,
                    half_life_hours REAL DEFAULT 168.0,
                    attention_weight REAL DEFAULT 0.5,
                    affective_valence REAL,
                    affective_arousal REAL,
                    event_time TIMESTAMPTZ,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    last_accessed_at TIMESTAMPTZ,
                    access_count INTEGER DEFAULT 0,
                    decayed_at TIMESTAMPTZ,
                    session_id TEXT DEFAULT '',
                    owner_id TEXT DEFAULT '',
                    source TEXT DEFAULT 'user_input',
                    tags JSONB DEFAULT '[]',
                    context JSONB DEFAULT '{{}}',
                    related_memories JSONB DEFAULT '[]',
                    consolidated_from JSONB DEFAULT '[]',
                    consolidated_to TEXT,
                    embedding JSONB,
                    embedding_model TEXT,
                    metadata JSONB DEFAULT '{{}}',
                    version INTEGER DEFAULT 1
                )
            """)
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_content_hash
                ON {self._table} (content_hash)
            """)
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_session
                ON {self._table} (session_id)
            """)
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_owner
                ON {self._table} (owner_id)
            """)
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_lifecycle
                ON {self._table} (lifecycle)
            """)
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_context_gin
                ON {self._table} USING GIN (context)
            """)

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def insert(self, record: MemoryRecord) -> str:
        async with self._pool.acquire() as conn:
            if record.content_hash:
                existing = await conn.fetchval(
                    f"SELECT memory_id FROM {self._table} WHERE content_hash = $1",
                    record.content_hash,
                )
                if existing:
                    return existing
            row = self._record_to_row(record)
            columns = list(row.keys())
            placeholders = [f"${i}" for i in range(1, len(columns) + 1)]
            await conn.execute(
                f"INSERT INTO {self._table} ({', '.join(columns)}) "
                f"VALUES ({', '.join(placeholders)}) "
                f"ON CONFLICT (memory_id) DO NOTHING",
                *row.values(),
            )
            return record.memory_id

    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        ids = []
        async with self._pool.acquire() as conn:
            for record in records:
                mid = await self._try_insert(conn, record)
                ids.append(mid)
        return ids

    async def _try_insert(self, conn, record: MemoryRecord) -> str:
        if record.content_hash:
            existing = await conn.fetchval(
                f"SELECT memory_id FROM {self._table} WHERE content_hash = $1",
                record.content_hash,
            )
            if existing:
                return existing
        row = self._record_to_row(record)
        columns = list(row.keys())
        placeholders = [f"${i}" for i in range(1, len(columns) + 1)]
        await conn.execute(
            f"INSERT INTO {self._table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(placeholders)}) "
            f"ON CONFLICT (memory_id) DO NOTHING",
            *row.values(),
        )
        return record.memory_id

    async def update(self, record: MemoryRecord) -> bool:
        async with self._pool.acquire() as conn:
            existing = await conn.fetchrow(
                f"SELECT version FROM {self._table} WHERE memory_id = $1",
                record.memory_id,
            )
            if existing is None:
                return False
            if existing["version"] != record.version:
                return False
            record.version += 1
            record.updated_at = datetime.now(timezone.utc)
            row = self._record_to_row(record)
            del row["memory_id"]
            set_clause = ", ".join(f"{k} = ${i + 2}" for i, k in enumerate(row.keys()))
            await conn.execute(
                f"UPDATE {self._table} SET {set_clause} WHERE memory_id = $1",
                record.memory_id, *row.values(),
            )
            return True

    async def get(self, memory_id: str) -> MemoryRecord | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT * FROM {self._table} WHERE memory_id = $1", memory_id,
            )
            if row is None:
                return None
            return self._row_to_record(dict(row))

    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]:
        if not memory_ids:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM {self._table} WHERE memory_id = ANY($1)",
                memory_ids,
            )
            return [self._row_to_record(dict(r)) for r in rows]

    async def delete(self, memory_id: str) -> bool:
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                f"DELETE FROM {self._table} WHERE memory_id = $1", memory_id,
            )
            return result == "DELETE 1"

    async def delete_batch(self, memory_ids: list[str]) -> int:
        if not memory_ids:
            return 0
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                f"DELETE FROM {self._table} WHERE memory_id = ANY($1)",
                memory_ids,
            )
            # Parse affected count from result string like "DELETE N"
            try:
                return int(result.split()[-1])
            except (ValueError, IndexError):
                return 0

    async def count(self, filters: dict | None = None) -> int:
        async with self._pool.acquire() as conn:
            if filters:
                query, params = self._build_filter_query(
                    f"SELECT COUNT(*) FROM {self._table}", filters,
                )
                return await conn.fetchval(query, *params)
            return await conn.fetchval(f"SELECT COUNT(*) FROM {self._table}")

    async def size_bytes(self) -> int:
        async with self._pool.acquire() as conn:
            result = await conn.fetchval(
                f"SELECT COALESCE(SUM(content_size_bytes), 0) FROM {self._table}",
            )
            return result or 0

    async def list_all(self, limit: int = 100, offset: int = 0,
                       filters: dict | None = None) -> list[MemoryRecord]:
        async with self._pool.acquire() as conn:
            if filters:
                query, params = self._build_filter_query(
                    f"SELECT * FROM {self._table}", filters,
                )
                n = len(params)
                query += f" ORDER BY created_at DESC LIMIT ${n + 1} OFFSET ${n + 2}"
                rows = await conn.fetch(query, *params, limit, offset)
            else:
                rows = await conn.fetch(
                    f"SELECT * FROM {self._table} ORDER BY created_at DESC "
                    f"LIMIT $1 OFFSET $2", limit, offset,
                )
            return [self._row_to_record(dict(r)) for r in rows]

    def _build_filter_where(self, filters: dict) -> tuple[str, list]:
        conditions = []
        params = []
        for key, value in filters.items():
            if isinstance(value, list):
                conditions.append(f"{key} = ANY(${len(params) + 1})")
                params.append(value)
            else:
                conditions.append(f"{key} = ${len(params) + 1}")
                params.append(value)
        return (" AND ".join(conditions), params) if conditions else ("TRUE", [])

    def _record_to_row(self, record: MemoryRecord) -> dict:
        d = record.to_dict()
        json_cols = {"types", "type_weights", "tags", "context", "related_memories",
                     "consolidated_from", "metadata", "embedding"}
        for col in json_cols:
            if col in d and d[col] is not None:
                d[col] = json.dumps(d[col])
        for ts_col in ("event_time", "created_at", "updated_at", "last_accessed_at",
                       "decayed_at"):
            if ts_col in d and d[ts_col] is None:
                d[ts_col] = None
        return d

    def _row_to_record(self, row: dict) -> MemoryRecord:
        json_cols = {"types", "type_weights", "tags", "context", "related_memories",
                     "consolidated_from", "metadata", "embedding"}
        for col in json_cols:
            if col in row and isinstance(row[col], str):
                try:
                    row[col] = json.loads(row[col])
                except (json.JSONDecodeError, TypeError):
                    pass
        # Convert content from JSON string if needed
        if isinstance(row.get("content"), str):
            try:
                row["content"] = json.loads(row["content"])
            except (json.JSONDecodeError, TypeError):
                pass
        return MemoryRecord.from_dict(row)

    def _build_filter_query(self, base: str, filters: dict) -> tuple[str, list]:
        where, params = self._build_filter_where(filters)
        return f"{base} WHERE {where}", params
