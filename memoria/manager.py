from datetime import datetime, timezone
from typing import Any

from memoria.config import (
    DecayPolicyConfig,
    DictStoreConfig,
    MemoriaConfig,
    MySQLStoreConfig,
)
from memoria.index.base import AbstractMemoryIndex
from memoria.index.keyword_index import KeywordIndex
from memoria.index.temporal_index import TemporalIndex
from memoria.policy.base import AbstractMemoryPolicy
from memoria.policy.decay import DecayPolicy
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore
from memoria.store.dict_store import DictStore
from memoria.store.mysql_store import MySQLStore
from memoria.utils.hashing import hash_content

_RRF_K = 60


class MemoriaManager:
    """Memoria 记忆框架的统一入口。

    管理多个存储层、检索引擎和策略引擎，
    对外提供 store / recall / forget / remember / update / maintenance / stats 七个核心操作。
    多索引结果通过 RRF（Reciprocal Rank Fusion, k=60）融合排序。
    """

    def __init__(self, config: MemoriaConfig | None = None):
        """初始化 MemoriaManager。

        Args:
            config: 框架总配置，为 None 则使用默认配置。
        """
        self.config = config or MemoriaConfig()
        self._stores: dict[str, AbstractMemoryStore] = {}
        self._indexes: dict[str, list[AbstractMemoryIndex]] = {}
        self._policies: dict[str, AbstractMemoryPolicy] = {}
        self._initialized = False

    async def initialize(self) -> None:
        """初始化所有存储引擎、检索引擎和策略引擎。

        根据配置构建各层的 Store / Index / Policy 实例并调用其初始化方法。
        重复调用安全（已初始化时直接返回）。
        """
        if self._initialized:
            return
        self._build_stores()
        self._build_indexes()
        self._build_policies()
        for store in self._stores.values():
            await store.initialize()
        self._initialized = True

    async def close(self) -> None:
        """关闭所有存储引擎并清空内部状态。

        关闭后如需再次使用需重新调用 initialize。
        """
        for store in self._stores.values():
            await store.close()
        self._stores.clear()
        self._indexes.clear()
        self._policies.clear()
        self._initialized = False

    # ── Core API ──

    async def store(
        self,
        content: Any,
        *,
        layer: str | None = None,
        types: list[str] | None = None,
        importance: float = 0.5,
        half_life_hours: float | None = None,
        session_id: str = "",
        owner_id: str = "",
        source: str = "user_input",
        tags: list[str] | None = None,
        context: dict | None = None,
        event_time: datetime | None = None,
    ) -> str:
        """存储一条新记忆。

        对 content 做 SHA256 哈希用于去重，构建 MemoryRecord 后写入指定层存储，
        同时索引到该层关联的所有检索引擎。

        Args:
            content: 记忆内容，支持 str / dict / list 等任意类型。
            layer: 目标存储层，默认使用配置中的 default_layer。
            types: 记忆类型列表，如 ["episodic", "semantic"]。
            importance: 初始重要度 0.0~1.0，影响衰减速度和召回排序。
            half_life_hours: 半衰期（小时），默认 168（7 天）。
            session_id: 会话 ID，用于会话级隔离。
            owner_id: 所有者 ID，用于多用户隔离。
            source: 记忆来源标识，如 "user_input"、"system"。
            tags: 标签列表，用于过滤和检索。
            context: 上下文元数据字典。
            event_time: 事件发生时间，用于时序检索。

        Returns:
            新记忆的 memory_id。

        Raises:
            ValueError: 指定的层没有配置对应的存储引擎。
        """
        if not self._initialized:
            await self.initialize()
        layer = layer or self.config.default_layer
        store = self._stores.get(layer)
        if store is None:
            raise ValueError(
                f"No store configured for layer '{layer}'. Available: {list(self._stores)}"
            )

        content_str = str(content)
        record = MemoryRecord(
            layer=layer,
            types=types or [],
            content=content,
            content_hash=hash_content(content),
            content_size_bytes=len(content_str.encode("utf-8")),
            importance=importance,
            strength=importance,
            half_life_hours=half_life_hours or 168.0,
            session_id=session_id,
            owner_id=owner_id,
            source=source,
            tags=tags or [],
            context=context or {},
            event_time=event_time,
        )

        memory_id = await store.insert(record)
        await self._index_record(record)
        return memory_id

    async def recall(
        self,
        query: str | None = None,
        *,
        memory_id: str | None = None,
        layers: list[str] | None = None,
        types: list[str] | None = None,
        session_id: str | None = None,
        owner_id: str | None = None,
        tags: list[str] | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        lifecycle: str | None = None,
        min_strength: float | None = None,
        limit: int | None = None,
        include_forgotten: bool = False,
    ) -> list[MemoryRecord]:
        """检索记忆。

        支持按 ID 直接查找、按关键词检索、按时间范围检索，
        多索引结果通过 RRF 融合排序。支持按层、类型、会话、标签、
        生命周期状态、强度等条件过滤。检索后自动更新访问计数和时间。

        Args:
            query: 关键词查询字符串，用于 KeywordIndex 检索。
            memory_id: 直接按 ID 查找（优先级最高，忽略其他检索条件）。
            layers: 限定检索的存储层，默认所有已配置索引的层。
            types: 按记忆类型过滤（交集匹配）。
            session_id: 按会话 ID 过滤。
            owner_id: 按所有者 ID 过滤。
            tags: 按标签过滤（交集匹配）。
            time_range: 时间范围元组 (start, end)，用于 TemporalIndex 检索。
            lifecycle: 按生命周期状态过滤。
            min_strength: 最小强度阈值过滤。
            limit: 返回结果数上限，默认使用配置的 default_limit。
            include_forgotten: 是否包含已遗忘的记忆，默认 False。

        Returns:
            按 RRF 得分降序排列的记忆记录列表，已自动更新 last_accessed_at 和 access_count。
        """
        if not self._initialized:
            await self.initialize()
        limit = limit or self.config.default_limit

        if memory_id:
            for store in self._stores.values():
                record = await store.get(memory_id)
                if record:
                    return [record]
            return []

        filters = {}
        if layers:
            filters["layer"] = layers
        if types:
            pass
        if session_id:
            filters["session_id"] = session_id
        if owner_id:
            filters["owner_id"] = owner_id
        if lifecycle:
            filters["lifecycle"] = lifecycle
        if not include_forgotten:
            filters["lifecycle"] = [s for s in (
                ["recorded", "activated", "decayed", "consolidated"]
                if not lifecycle else [lifecycle]
            ) if s]

        index_layers = layers or list(self._indexes.keys())

        all_ranked: dict[str, list[tuple[str, int]]] = {}

        for layer_name in index_layers:
            for idx in self._indexes.get(layer_name, []):
                idx_name = f"{layer_name}:{type(idx).__name__}"
                if isinstance(idx, KeywordIndex) and query:
                    results = await idx.search(query, filters=filters, limit=limit * 3)
                elif isinstance(idx, TemporalIndex) and time_range:
                    results = await idx.search(time_range, filters=filters, limit=limit * 3)
                else:
                    continue
                for rank, (mid, score) in enumerate(results):
                    if mid not in all_ranked:
                        all_ranked[mid] = []
                    all_ranked[mid].append((idx_name, rank))

        rrf_scores: list[tuple[str, float]] = []
        for mid, rankings in all_ranked.items():
            rrf = sum(1.0 / (_RRF_K + rank) for _, rank in rankings)
            rrf_scores.append((mid, rrf))
        rrf_scores.sort(key=lambda x: x[1], reverse=True)
        top_ids = [mid for mid, _ in rrf_scores[:limit]]

        records = await self._fetch_records(top_ids, index_layers)

        if types:
            records = [r for r in records if set(types) & set(r.types)]
        if tags:
            records = [r for r in records if set(tags) & set(r.tags)]
        if min_strength is not None:
            records = [r for r in records if r.strength >= min_strength]

        for r in records:
            r.last_accessed_at = datetime.now(timezone.utc)
            r.access_count += 1

        return records[:limit]

    async def forget(self, memory_id: str) -> bool:
        """主动遗忘指定记忆。

        将记忆强度设为 0、生命周期标记为 forgotten、从索引中移除，
        并通过存储引擎持久化状态变更。

        Args:
            memory_id: 要遗忘的记忆 ID。

        Returns:
            是否成功遗忘（找不到记忆返回 False）。
        """
        if not self._initialized:
            await self.initialize()
        record = await self._find_record(memory_id)
        if record is None:
            return False
        record.strength = 0.0
        record.lifecycle = "forgotten"
        record.decayed_at = datetime.now(timezone.utc)
        await self._deindex_record(memory_id)
        store = self._stores.get(record.layer)
        if store:
            await store.update(record)
        return True

    async def remember(self, memory_id: str) -> bool:
        """重新激活已遗忘的记忆。

        将强度恢复至 importance × 0.5、生命周期重置为 recorded、
        清空衰减时间戳和访问计数，并重新加入索引。

        Args:
            memory_id: 要重新激活的记忆 ID。

        Returns:
            是否成功激活（找不到记忆返回 False）。
        """
        if not self._initialized:
            await self.initialize()
        record = await self._find_record(memory_id)
        if record is None:
            return False
        record.strength = record.importance * 0.5
        record.lifecycle = "recorded"
        record.decayed_at = None
        record.access_count = 0
        await self._index_record(record)
        store = self._stores.get(record.layer)
        if store:
            await store.update(record)
        return True

    async def update(self, memory_id: str, **kwargs) -> bool:
        """更新记忆的任意字段。

        使用乐观锁机制，version 不匹配时更新失败。

        Args:
            memory_id: 要更新的记忆 ID。
            **kwargs: 要更新的字段名和值，仅更新 MemoryRecord 存在的属性。

        Returns:
            是否更新成功。
        """
        if not self._initialized:
            await self.initialize()
        record = await self._find_record(memory_id)
        if record is None:
            return False
        for key, value in kwargs.items():
            if hasattr(record, key):
                setattr(record, key, value)
        record.updated_at = datetime.now(timezone.utc)
        store = self._stores.get(record.layer)
        if store:
            return await store.update(record)
        return False

    async def maintenance(self) -> dict:
        """执行记忆维护：对所有活跃记忆运行衰减策略。

        遍历所有存储层，分批获取 recorded / activated / decayed 状态的记忆，
        通过 DecayPolicy 批量评估，将强度过低的标记为 forgotten 并从索引移除。

        Returns:
            {"decayed": n, "forgotten": n}，统计本次维护中新衰减和新遗忘的记忆数。
        """
        if not self._initialized:
            await self.initialize()
        result = {"decayed": 0, "forgotten": 0}

        for layer_name, store in self._stores.items():
            offset = 0
            while True:
                batch = await store.list_all(
                    limit=100, offset=offset,
                    filters={"lifecycle": ["recorded", "activated", "decayed"]},
                )
                if not batch:
                    break
                decay = self._policies.get("decay")
                if decay:
                    evaluated = await decay.evaluate_batch(batch)
                    for record in evaluated:
                        if record.lifecycle == "forgotten":
                            result["forgotten"] += 1
                            await self._deindex_record(record.memory_id)
                        elif record.lifecycle == "decayed":
                            result["decayed"] += 1
                        await store.update(record)
                offset += 100

        return result

    async def stats(self) -> dict:
        """获取各存储层的统计信息。

        Returns:
            {layer_name: {"total": n, "by_lifecycle": {"recorded": n, ...}}, ...}
            按层展示总记忆数和各生命周期状态的记忆数。
        """
        if not self._initialized:
            await self.initialize()
        result = {}
        for layer_name, store in self._stores.items():
            total = await store.count()
            by_lifecycle = {}
            for lc in ["recorded", "activated", "decayed", "consolidated", "forgotten"]:
                n = await store.count({"lifecycle": lc})
                if n > 0:
                    by_lifecycle[lc] = n
            result[layer_name] = {"total": total, "by_lifecycle": by_lifecycle}
        return result

    # ── Internal ──

    def _build_stores(self) -> None:
        """根据配置构建各层存储引擎实例。

        DictStoreConfig → DictStore, MySQLStoreConfig → MySQLStore。
        """
        for layer_name, cfg in self.config.stores.items():
            if isinstance(cfg, DictStoreConfig):
                self._stores[layer_name] = DictStore(cfg)
            elif isinstance(cfg, MySQLStoreConfig):
                self._stores[layer_name] = MySQLStore(cfg)

    def _build_indexes(self) -> None:
        """根据配置构建各层检索引擎实例。

        "keyword" → KeywordIndex, "temporal" → TemporalIndex。
        """
        for layer_name, index_names in self.config.indexes.items():
            self._indexes[layer_name] = []
            for name in index_names:
                if name == "keyword":
                    self._indexes[layer_name].append(KeywordIndex())
                elif name == "temporal":
                    self._indexes[layer_name].append(TemporalIndex())

    def _build_policies(self) -> None:
        """根据配置构建策略引擎实例。

        DecayPolicyConfig → DecayPolicy。
        """
        for policy_name, cfg in self.config.policies.items():
            if isinstance(cfg, DecayPolicyConfig):
                self._policies[policy_name] = DecayPolicy(cfg)

    async def _index_record(self, record: MemoryRecord) -> None:
        """将记忆索引到其所在层的所有检索引擎。"""
        for idx in self._indexes.get(record.layer, []):
            await idx.index(record)

    async def _deindex_record(self, memory_id: str) -> None:
        """从所有层的所有检索引擎中移除指定记忆。"""
        for index_list in self._indexes.values():
            for idx in index_list:
                await idx.deindex(memory_id)

    async def _find_record(self, memory_id: str) -> MemoryRecord | None:
        """遍历所有存储层查找指定 ID 的记忆，返回第一条匹配记录。

        Args:
            memory_id: 要查找的记忆 ID。

        Returns:
            找到的 MemoryRecord，未找到返回 None。
        """
        for store in self._stores.values():
            record = await store.get(memory_id)
            if record:
                return record
        return None

    async def _fetch_records(
        self, memory_ids: list[str], layers: list[str]
    ) -> list[MemoryRecord]:
        """从指定层的存储中批量获取记录，按 ID 去重。

        Args:
            memory_ids: 要获取的记忆 ID 列表。
            layers: 限定查找的存储层列表。

        Returns:
            找到的 MemoryRecord 列表，保持输入顺序（首次出现优先）。
        """
        records: list[MemoryRecord] = []
        seen: set[str] = set()
        for layer_name in layers:
            store = self._stores.get(layer_name)
            if store is None:
                continue
            for mid in memory_ids:
                if mid in seen:
                    continue
                record = await store.get(mid)
                if record:
                    records.append(record)
                    seen.add(mid)
        return records
