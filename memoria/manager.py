import asyncio
from datetime import datetime, timezone
from typing import Any

from memoria.config import (
    ConsolidationPolicyConfig,
    DecayPolicyConfig,
    DictStoreConfig,
    EmbeddingIndexConfig,
    FileStoreConfig,
    MemoriaConfig,
    MySQLStoreConfig,
    PostgresStoreConfig,
    RedisStoreConfig,
    RetentionPolicyConfig,
    SensoryStoreConfig,
)
from memoria.index.base import AbstractMemoryIndex
from memoria.index.embedding_index import EmbeddingIndex
from memoria.index.keyword_index import KeywordIndex
from memoria.index.temporal_index import TemporalIndex
from memoria.policy.base import AbstractMemoryPolicy
from memoria.policy.decay import DecayPolicy
from memoria.record import MemoryRecord
from memoria.store.base import AbstractMemoryStore
from memoria.store.dict_store import DictStore
from memoria.store.file_store import FileStore
from memoria.store.mysql_store import MySQLStore
from memoria.store.postgres_store import PostgresStore
from memoria.store.redis_store import RedisStore
from memoria.store.sensory_store import SensoryMemoryStore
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
        self._llm_provider = None
        self._embedding_provider = None
        self._initialized = False
        self._auto_maintenance_task: asyncio.Task | None = None
        self._pipeline_cache: dict = {}
        self._emotion_call_count: int = 0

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
        self._llm_provider = self._build_llm_provider()
        self._embedding_provider = self._build_embedding_provider()
        for store in self._stores.values():
            await store.initialize()
        self._initialized = True

    async def close(self) -> None:
        """关闭所有存储引擎并清空内部状态。

        关闭后如需再次使用需重新调用 initialize。
        """
        await self.stop_auto_maintenance()
        for store in self._stores.values():
            await store.close()
        self._stores.clear()
        self._indexes.clear()
        self._policies.clear()
        self._pipeline_cache.clear()
        self._emotion_call_count = 0
        self._initialized = False

    # ── Core API ──

    async def store(
        self,
        content: Any,
        *,
        layer: str | None = None,
        types: list[str] | None = None,
        auto_classify: bool = False,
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
        types_list = types or []

        if auto_classify and not types_list and self._llm_provider:
            types_list = await self._classify_types(content_str)

        type_weights: dict[str, float] = {}
        valence: float | None = None
        arousal: float | None = None

        if "affective" in types_list:
            valence = 0.0
            arousal = 0.5
        if "spatial" in types_list:
            ctx = context or {}
            if "location" not in ctx:
                ctx["location"] = ""
            context = ctx

        record = MemoryRecord(
            layer=layer,
            types=types_list,
            type_weights=type_weights,
            affective_valence=valence,
            affective_arousal=arousal,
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
        min_type_weight: float | None = None,
        limit: int | None = None,
        include_forgotten: bool = False,
        reference_time: "datetime | None" = None,
        aggregate_by: str | None = None,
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
            min_type_weight: 类型权重最小值，过滤 type_weights 中所有值低于此阈值的记录。
            limit: 返回结果数上限，默认使用配置的 default_limit。
            include_forgotten: 是否包含已遗忘的记忆，默认 False。
            reference_time: 参考时间（用于时间衰减加权），越接近此时间的消息得分越高。
            aggregate_by: 聚合维度，如 "session_id" 按会话聚合后排序（用于多会话检索）。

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

        # Type routing: give preference to certain index types based on memory types
        _EMBEDDING_TYPES = {"semantic", "episodic", "spatial", "affective", "social"}
        _KEYWORD_TYPES = {"procedural", "relational", "meta"}
        do_route = self.config.enable_type_routing and types

        all_ranked: dict[str, list[tuple[str, int, float]]] = {}
        index_used = False

        for layer_name in index_layers:
            for idx in self._indexes.get(layer_name, []):
                idx_name = f"{layer_name}:{type(idx).__name__}"
                if isinstance(idx, KeywordIndex) and query:
                    results = await idx.search(query, filters=filters, limit=limit * 3)
                    index_used = True
                elif isinstance(idx, TemporalIndex) and time_range:
                    results = await idx.search(time_range, filters=filters, limit=limit * 3)
                    index_used = True
                elif isinstance(idx, EmbeddingIndex) and query:
                    if isinstance(query, str) and self._embedding_provider:
                        vec = (await self._embedding_provider.embed([query]))[0]
                        results = await idx.search(vec, filters=filters, limit=limit * 3)
                    else:
                        results = await idx.search(query, filters=filters, limit=limit * 3)
                    index_used = True
                else:
                    continue

                # Route: boost preferred index types for this query's memory types
                route_boost = 1.0
                if do_route:
                    query_types = set(types)
                    is_embedding = isinstance(idx, EmbeddingIndex)
                    is_keyword = isinstance(idx, KeywordIndex)
                    if is_embedding and (query_types & _EMBEDDING_TYPES):
                        route_boost = 1.5
                    elif is_keyword and (query_types & _KEYWORD_TYPES):
                        route_boost = 1.5

                for rank, (mid, score) in enumerate(results):
                    if mid not in all_ranked:
                        all_ranked[mid] = []
                    all_ranked[mid].append((idx_name, rank, route_boost))

        if all_ranked:
            rrf_scores: list[tuple[str, float]] = []
            for mid, rankings in all_ranked.items():
                rrf = sum(boost / (_RRF_K + rank) for _, rank, boost in rankings)
                rrf_scores.append((mid, rrf))
            rrf_scores.sort(key=lambda x: x[1], reverse=True)

            # Fetch extra records when re-ranking (temporal decay / session agg)
            fetch_multiplier = 3 if (reference_time or aggregate_by) else 1
            top_ids = [mid for mid, _ in rrf_scores[:limit * fetch_multiplier]]
            records = await self._fetch_records(top_ids, index_layers)

            # Build mid → RRF score map for re-weighting
            score_map: dict[str, float] = {mid: score for mid, score in rrf_scores}

            # S2: Temporal decay weighting
            if reference_time and records:
                records = self._apply_temporal_decay(
                    records, score_map, reference_time
                )

            # S3: Session-level aggregation
            if aggregate_by and records:
                records = self._aggregate_records(
                    records, score_map, aggregate_by, limit
                )
            else:
                # Default: sort by (possibly decayed) RRF scores
                records.sort(
                    key=lambda r: score_map.get(r.memory_id, 0), reverse=True
                )
        elif not index_used:
            # No index could fire. Fall back to store scan only when
            # explicit non-query filters are present (types/session/owner/tags/lifecycle).
            has_explicit_filters = bool(
                types or tags or session_id or owner_id
                or lifecycle is not None or min_strength is not None
                or min_type_weight is not None or time_range is not None
            )
            if has_explicit_filters:
                records: list[MemoryRecord] = []
                for layer_name in index_layers:
                    store = self._stores.get(layer_name)
                    if store is None:
                        continue
                    page = await store.list_all(
                        limit=limit * 3, offset=0,
                        filters=filters if filters else None,
                    )
                    records.extend(page)
            else:
                records = []
        else:
            records = []

        if types:
            records = [r for r in records if set(types) & set(r.types)]
        if tags:
            records = [r for r in records if set(tags) & set(r.tags)]
        if time_range:
            start, end = time_range
            if start:
                records = [
                    r for r in records
                    if (r.event_time or r.created_at) and (r.event_time or r.created_at) >= start
                ]
            if end:
                records = [
                    r for r in records
                    if (r.event_time or r.created_at) and (r.event_time or r.created_at) <= end
                ]
        if min_strength is not None:
            records = [r for r in records if r.strength >= min_strength]
        if min_type_weight is not None:
            records = [
                r for r in records
                if r.type_weights and max(r.type_weights.values(), default=0) >= min_type_weight
            ]

        for r in records:
            r.last_accessed_at = datetime.now(timezone.utc)
            r.access_count += 1

        return records[:limit]

    async def contextual_recall(
        self,
        query: str,
        *,
        layers: list[str] | None = None,
        types: list[str] | None = None,
        session_id: str | None = None,
        owner_id: str | None = None,
        limit: int | None = None,
    ) -> "MemoryContext":
        """五管线上下文召回：返回包含参考信息、用户画像、技能、情绪、约束的 MemoryContext。

        原 recall() 保持不变，返回 list[MemoryRecord]。本方法在其基础上聚合多管线输出。
        """
        from memoria.context import (
            Constraint,
            EmotionalState,
            MemoryContext,
            Skill,
            UserProfile,
        )

        limit = limit or self.config.default_limit
        records = await self.recall(
            query=query, layers=layers, types=types,
            session_id=session_id, owner_id=owner_id, limit=limit * 2,
        )

        reference = await self._pipeline_reference(records, query)
        profile = await self._pipeline_profile(session_id=session_id, owner_id=owner_id)
        skills = await self._pipeline_skills(query, session_id=session_id)
        emotion = await self._pipeline_emotion(session_id=session_id, query=query)
        constraints = await self._pipeline_constraints(session_id=session_id, owner_id=owner_id)

        return MemoryContext(
            query=query,
            reference_memories=reference,
            user_profile=profile,
            skills=skills,
            emotional_state=emotion,
            constraints=constraints,
            related_records=records,
        )

    async def _pipeline_reference(
        self, records: list[MemoryRecord], query: str
    ) -> list[MemoryRecord]:
        """参考信息管线：episodic/semantic/spatial 类型记忆排序后返回。"""
        ref_types = {"episodic", "semantic", "spatial"}
        refs = [r for r in records if set(r.types) & ref_types]
        refs.sort(key=lambda r: r.strength, reverse=True)
        return refs[:5]

    async def _pipeline_profile(
        self, session_id: str | None = None, owner_id: str | None = None
    ) -> "UserProfile":
        """用户画像管线：聚合社交记忆构建用户画像。结果按 session 缓存。"""
        from memoria.context import UserProfile

        cache_key = f"profile:{session_id}:{owner_id}"
        cached = self._pipeline_cache.get(cache_key)
        if cached:
            return cached

        profile = UserProfile()
        filters = {"layer": ["working", "short_term", "long_term"]}
        if owner_id:
            filters["owner_id"] = owner_id

        social_records: list[MemoryRecord] = []
        for store in self._stores.values():
            offset = 0
            while True:
                batch = await store.list_all(limit=100, offset=offset, filters=filters)
                if not batch:
                    break
                social_records.extend([r for r in batch if "social" in r.types])
                offset += 100
                if len(social_records) >= 200:
                    break

        profile.interaction_count = len(social_records)
        traits: dict[str, int] = {}
        prefs: dict[str, int] = {}
        for r in social_records:
            content_str = str(r.content).lower()
            for trait_word in ("expert", "beginner", "patient", "detail-oriented",
                               "creative", "analytical", "visual", "verbal"):
                if trait_word in content_str:
                    traits[trait_word] = traits.get(trait_word, 0) + 1
            if "prefers" in content_str or "偏好" in content_str or "喜欢" in content_str:
                words = content_str.replace("prefers", "").replace("偏好", "").replace("喜欢", "").strip()
                if words:
                    prefs[words[:50]] = prefs.get(words[:50], 0) + 1

        profile.traits = dict(sorted(traits.items(), key=lambda x: x[1], reverse=True)[:10])
        profile.preferences = [k for k, _ in sorted(prefs.items(), key=lambda x: x[1], reverse=True)[:5]]
        self._pipeline_cache[cache_key] = profile
        return profile

    async def _pipeline_skills(
        self, query: str, session_id: str | None = None
    ) -> list["Skill"]:
        """技能激活管线：匹配程序性记忆的条件并激活技能。"""
        from memoria.context import Skill

        skills: list[Skill] = []
        query_lower = query.lower()

        for store in self._stores.values():
            offset = 0
            while True:
                batch = await store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    if "procedural" not in r.types:
                        continue
                    content_str = str(r.content).lower()
                    ctx = r.context or {}
                    condition = ctx.get("condition", "")
                    if condition and condition.lower() in query_lower:
                        steps = ctx.get("steps", [])
                        skills.append(Skill(
                            name=ctx.get("name", content_str[:50]),
                            condition=condition,
                            steps=steps if isinstance(steps, list) else [str(steps)],
                            confidence=r.strength,
                            source_memory_id=r.memory_id,
                        ))
                offset += 100
        skills.sort(key=lambda s: s.confidence, reverse=True)
        return skills[:5]

    # Emotion words that trigger recalculation regardless of cooldown
    _EMOTION_WORDS: set[str] = {
        "开心", "高兴", "兴奋", "喜欢", "爱", "幸福", "满意", "惊喜",
        "难过", "伤心", "悲伤", "生气", "愤怒", "焦虑", "害怕", "恐惧",
        "紧张", "担心", "烦躁", "失望", "沮丧", "委屈", "感动", "激动",
        "平静", "放松", "疲惫", "无聊", "困惑", "好奇",
        "happy", "sad", "angry", "excited", "scared", "worried",
        "anxious", "depressed", "frustrated", "joy", "fear", "love",
        "hate", "calm", "tired", "bored", "confused",
    }

    async def _pipeline_emotion(
        self, session_id: str | None = None, query: str = ""
    ) -> "EmotionalState":
        """情绪状态管线：从最近情感记忆中推断当前情绪。

        每 5 次调用重新计算；或当 query 包含情绪词时强制刷新。
        """
        from memoria.context import EmotionalState

        cache_key = f"emotion:{session_id}"
        self._emotion_call_count += 1

        has_emotion_word = query and any(
            w in query for w in self._EMOTION_WORDS
        )

        if not has_emotion_word and self._emotion_call_count % 5 != 0:
            cached = self._pipeline_cache.get(cache_key)
            if cached:
                return cached

        affective_records: list[MemoryRecord] = []
        for store in self._stores.values():
            offset = 0
            while True:
                batch = await store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    if "affective" in r.types:
                        affective_records.append(r)
                offset += 100
                if len(affective_records) >= 50:
                    break

        recent = sorted(
            affective_records,
            key=lambda r: r.created_at,
            reverse=True,
        )[:10]

        if not recent:
            return EmotionalState()

        valences = [r.affective_valence for r in recent if r.affective_valence is not None]
        arousals = [r.affective_arousal for r in recent if r.affective_arousal is not None]
        avg_valence = sum(valences) / len(valences) if valences else 0.0
        avg_arousal = sum(arousals) / len(arousals) if arousals else 0.0

        # Simple trend detection from linear regression on valence
        trend = "stable"
        if len(valences) >= 3:
            n = len(valences)
            x_mean = (n - 1) / 2
            y_mean = sum(valences) / n
            num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(valences))
            den = sum((i - x_mean) ** 2 for i in range(n))
            if den > 0:
                slope = num / den
                if slope > 0.05:
                    trend = "rising"
                elif slope < -0.05:
                    trend = "falling"

        dominant = "neutral"
        if avg_valence > 0.3 and avg_arousal > 0.6:
            dominant = "excited"
        elif avg_valence > 0.3:
            dominant = "happy"
        elif avg_valence < -0.3 and avg_arousal > 0.6:
            dominant = "angry"
        elif avg_valence < -0.3:
            dominant = "sad"
        elif avg_arousal > 0.6:
            dominant = "alert"

        state = EmotionalState(
            valence=round(avg_valence, 2),
            arousal=round(avg_arousal, 2),
            trend=trend,
            dominant_emotion=dominant,
            sample_count=len(recent),
        )
        self._pipeline_cache[cache_key] = state
        return state

    async def _pipeline_constraints(
        self, session_id: str | None = None, owner_id: str | None = None
    ) -> "Constraint":
        """约束条件管线：从元记忆和关系记忆中提取行为约束。结果按 session 缓存。"""
        from memoria.context import Constraint

        cache_key = f"constraints:{session_id}:{owner_id}"
        cached = self._pipeline_cache.get(cache_key)
        if cached:
            return cached

        constraint = Constraint()
        for store in self._stores.values():
            offset = 0
            while True:
                batch = await store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    types_set = set(r.types)
                    if "meta" in types_set:
                        content_str = str(r.content).lower()
                        ctx = r.context or {}
                        if "prohibition" in content_str or ctx.get("type") == "prohibition":
                            constraint.prohibitions.append(str(r.content))
                        elif "avoidance" in content_str or ctx.get("type") == "avoidance":
                            constraint.avoidances.append(str(r.content))
                    if "relational" in types_set:
                        ctx = r.context or {}
                        if ctx.get("type") == "permission":
                            constraint.permissions.append(str(r.content))
                        elif ctx.get("type") == "notification":
                            constraint.notifications.append(str(r.content))
                offset += 100
        self._pipeline_cache[cache_key] = constraint
        return constraint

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
        store = self._stores.get(record.layer)
        if store:
            await store.update(record)
            await self._deindex_record(memory_id)
            await self._index_record(record)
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
        内容变更后自动重建索引。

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
        content_changed = "content" in kwargs and kwargs["content"] != record.content
        for key, value in kwargs.items():
            if hasattr(record, key):
                setattr(record, key, value)
        record.updated_at = datetime.now(timezone.utc)
        store = self._stores.get(record.layer)
        if store:
            ok = await store.update(record)
            if ok and content_changed:
                await self._deindex_record(memory_id)
                await self._index_record(record)
            return ok
        return False

    async def focus(self, memory_id: str, boost: float = 0.3) -> bool:
        """提升指定记忆的注意力权重。

        Args:
            memory_id: 目标记忆 ID。
            boost: 注意力权重增量，默认 0.3。

        Returns:
            是否成功聚焦（找不到记忆返回 False）。
        """
        if not self._initialized:
            await self.initialize()
        record = await self._find_record(memory_id)
        if record is None:
            return False
        record.attention_weight = min(1.0, record.attention_weight + boost)
        record.updated_at = datetime.now(timezone.utc)
        store = self._stores.get(record.layer)
        if store:
            await store.update(record)
        return True

    async def defocus(self, memory_id: str, drop: float = 0.3) -> bool:
        """降低指定记忆的注意力权重。

        Args:
            memory_id: 目标记忆 ID。
            drop: 注意力权重减量，默认 0.3。

        Returns:
            是否成功失焦（找不到记忆返回 False）。
        """
        if not self._initialized:
            await self.initialize()
        record = await self._find_record(memory_id)
        if record is None:
            return False
        record.attention_weight = max(0.0, record.attention_weight - drop)
        record.updated_at = datetime.now(timezone.utc)
        store = self._stores.get(record.layer)
        if store:
            await store.update(record)
        return True

    async def link(self, source_id: str, predicate: str, target_id: str) -> bool:
        """创建两条记忆之间的关系边。

        Args:
            source_id: 源记忆 ID。
            predicate: 关系谓词（如 "relates_to", "depends_on", "contradicts"）。
            target_id: 目标记忆 ID。

        Returns:
            是否创建成功（两条记忆都存在时返回 True）。
        """
        if not self._initialized:
            await self.initialize()
        source = await self._find_record(source_id)
        target = await self._find_record(target_id)
        if source is None or target is None:
            return False
        if target_id not in source.related_memories:
            source.related_memories.append(target_id)
        source.updated_at = datetime.now(timezone.utc)
        store = self._stores.get(source.layer)
        if store:
            await store.update(source)
        return True

    async def query_archive(
        self,
        query: str | None = None,
        *,
        time_range: tuple[datetime, datetime] | None = None,
        tags: list[str] | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        """查询 L4 档案记忆。

        Args:
            query: 关键词查询。
            time_range: 时间范围过滤。
            tags: 标签过滤。
            limit: 返回结果数上限。

        Returns:
            匹配的档案记忆列表。
        """
        if not self._initialized:
            await self.initialize()
        archive_store = self._stores.get("archive")
        if archive_store is None:
            return []

        filters = {"lifecycle": "archived"}
        if tags:
            filters["tags"] = tags

        results: list[MemoryRecord] = []
        offset = 0
        while True:
            batch = await archive_store.list_all(limit=100, offset=offset, filters=filters)
            if not batch:
                break
            if time_range:
                start, end = time_range
                batch = [r for r in batch if r.created_at and start <= r.created_at <= end]
            if query:
                q_lower = query.lower()
                batch = [r for r in batch if q_lower in str(r.content).lower() or q_lower in str(r.summary or "").lower()]
            results.extend(batch)
            if len(results) >= limit:
                break
            offset += 100
        return results[:limit]

    async def export_memories(
        self,
        layers: list[str] | None = None,
        session_id: str | None = None,
        owner_id: str | None = None,
    ) -> list[dict]:
        """导出指定层的记忆为 dict 列表（用于数据迁移/备份）。

        Args:
            layers: 要导出的层列表，默认所有层。
            session_id: 可选按会话过滤。
            owner_id: 可选按所有者过滤。

        Returns:
            MemoryRecord.to_dict() 的列表。
        """
        if not self._initialized:
            await self.initialize()
        export_data: list[dict] = []
        target_layers = layers or list(self._stores.keys())
        for layer_name in target_layers:
            store = self._stores.get(layer_name)
            if store is None:
                continue
            filters = {}
            if session_id:
                filters["session_id"] = session_id
            if owner_id:
                filters["owner_id"] = owner_id
            offset = 0
            while True:
                batch = await store.list_all(limit=100, offset=offset, filters=filters if filters else None)
                if not batch:
                    break
                for r in batch:
                    export_data.append(r.to_dict())
                offset += 100
        return export_data

    async def import_memories(self, data: list[dict]) -> int:
        """从 dict 列表导入记忆（批量 restore）。

        Args:
            data: export_memories() 产出的 dict 列表。

        Returns:
            成功导入的记忆数。
        """
        if not self._initialized:
            await self.initialize()
        count = 0
        for d in data:
            record = MemoryRecord.from_dict(d)
            store = self._stores.get(record.layer)
            if store is None:
                continue
            await store.insert(record)
            await self._index_record(record)
            count += 1
        return count

    async def maintenance(self) -> dict:
        """执行记忆维护管线：Decay → Consolidation → Retention → LayerMigration。

        遍历所有存储层，分批获取 recorded / activated / decayed 状态的记忆，
        通过 DecayPolicy 批量评估，将强度过低的标记为 forgotten 并从索引移除。

        Returns:
            {"decayed": n, "forgotten": n, "flushed": n, "demoted": n,
             "promoted": n, "consolidated": n, "archived": n, "purged": n}
        """
        if not self._initialized:
            await self.initialize()
        result: dict = {"decayed": 0, "forgotten": 0}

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
                    # Separate deindex and update for batch efficiency
                    batch_updates = []
                    for record in evaluated:
                        if record.lifecycle == "forgotten":
                            result["forgotten"] += 1
                            await self._deindex_record(record.memory_id)
                        elif record.lifecycle == "decayed":
                            result["decayed"] += 1
                        batch_updates.append(record)
                    if hasattr(store, "update_batch"):
                        await store.update_batch(batch_updates)
                    else:
                        for record in batch_updates:
                            await store.update(record)
                offset += 100

        l2_result = await self._enforce_l2_sliding_window()
        result.update(l2_result)

        migration_result = await self._migrate_layers()
        result.update(migration_result)

        return result

    async def start_auto_maintenance(self) -> None:
        """启动后台自动维护任务（按配置的间隔定期执行 maintenance）。"""
        if self._auto_maintenance_task is not None:
            return
        if not self._initialized:
            await self.initialize()

        async def _loop():
            interval = self.config.auto_maintenance_interval_seconds
            while True:
                await asyncio.sleep(interval)
                try:
                    await self.maintenance()
                except Exception:
                    pass

        self._auto_maintenance_task = asyncio.create_task(_loop())

    async def stop_auto_maintenance(self) -> None:
        """停止后台自动维护任务。"""
        if self._auto_maintenance_task is not None:
            self._auto_maintenance_task.cancel()
            try:
                await self._auto_maintenance_task
            except asyncio.CancelledError:
                pass
            self._auto_maintenance_task = None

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

    async def _migrate_layers(self) -> dict:
        """执行层间迁移：L0→L1 flush, L1↔L2 升降级, L2→L3 整合, L3→L4 归档。

        Returns:
            {"flushed": n, "demoted": n, "promoted": n, "consolidated": n, "archived": n, "purged": n}
        """
        result = {"flushed": 0, "demoted": 0, "promoted": 0,
                  "consolidated": 0, "archived": 0, "purged": 0}
        now = datetime.now(timezone.utc)

        sensory_store = self._stores.get("sensory")
        working_store = self._stores.get("working")
        if sensory_store and working_store:
            if hasattr(sensory_store, "flush"):
                flushed = await sensory_store.flush()
                for record in flushed:
                    record.layer = "working"
                    record.updated_at = now
                    await working_store.insert(record)
                    await self._index_record(record)
                    result["flushed"] += 1

        working_store = self._stores.get("working")
        short_term_store = self._stores.get("short_term")
        if working_store and short_term_store:
            offset = 0
            while True:
                batch = await working_store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    if r.attention_weight < 0.15:
                        await working_store.delete(r.memory_id)
                        await self._deindex_record(r.memory_id)
                        r.layer = "short_term"
                        r.lifecycle = "decayed"
                        r.updated_at = now
                        await short_term_store.insert(r)
                        await self._index_record(r)
                        result["demoted"] += 1
                offset += 100

        if short_term_store and working_store:
            offset = 0
            while True:
                batch = await short_term_store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    if r.access_count > 5:
                        await short_term_store.delete(r.memory_id)
                        await self._deindex_record(r.memory_id)
                        r.layer = "working"
                        r.lifecycle = "activated"
                        r.attention_weight = max(r.attention_weight, 0.5)
                        r.updated_at = now
                        await working_store.insert(r)
                        await self._index_record(r)
                        result["promoted"] += 1
                offset += 100

        # L2→L3 consolidation via ConsolidationPolicy
        consolidation = self._policies.get("consolidation")
        if consolidation and short_term_store:
            long_term_store = self._stores.get("long_term")
            if long_term_store:
                consolidation._l3_store = long_term_store
            offset = 0
            while True:
                batch = await short_term_store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                before_cons = sum(1 for r in batch if r.lifecycle == "consolidated")
                await consolidation.evaluate_batch(batch)
                after_cons = sum(1 for r in batch if r.lifecycle == "consolidated")
                result["consolidated"] += after_cons - before_cons
                for r in batch:
                    await short_term_store.update(r)
                offset += 100

        # L3→L4 archive + purge via RetentionPolicy
        retention = self._policies.get("retention")
        if retention:
            long_term_store = self._stores.get("long_term")
            archive_store = self._stores.get("archive")
            if archive_store:
                retention._archive_store = archive_store
            all_stores = {**self._stores}
            retention._stores = all_stores

            all_records: list = []
            for layer_name, store in self._stores.items():
                if layer_name in ("sensory", "archive"):
                    continue
                offset = 0
                while True:
                    batch = await store.list_all(limit=100, offset=offset)
                    if not batch:
                        break
                    all_records.extend(batch)
                    offset += 100

            before_arch = sum(1 for r in all_records if r.lifecycle == "archived")
            before_purge = sum(1 for r in all_records if r.lifecycle == "purged")
            await retention.evaluate_batch(all_records)
            after_arch = sum(1 for r in all_records if r.lifecycle == "archived")
            after_purge = sum(1 for r in all_records if r.lifecycle == "purged")
            result["archived"] = after_arch - before_arch
            result["purged"] = after_purge - before_purge

            for r in all_records:
                store = self._stores.get(r.layer)
                if store and r.lifecycle in ("archived", "purged"):
                    await store.update(r)

        return result

    async def _classify_types(self, content: str) -> list[str]:
        """使用 LLM 自动对记忆内容进行类型分类。

        返回一个或多个记忆类型标签。
        """
        prompt = f"""你是一个记忆分类助手。分析以下内容，从以下 8 种记忆类型中选择最合适的（可选多个）：

- episodic: 事件、经历、情节记忆（用户做了什么、发生了什么）
- semantic: 事实、知识、概念、信息
- procedural: 步骤、流程、方法、操作指南、技能
- relational: 人际关系、社交互动、角色
- affective: 情感、情绪、感受
- spatial: 位置、空间、地理信息
- social: 社交偏好、用户画像、特质
- meta: 规则、约束、禁止、边界

内容：
{content[:1000]}

返回 JSON：
{{"types": ["类型1", "类型2"]}}

只选择真正匹配的类型，不要过度分类。大多数内容只需 1-2 个类型。"""

        result = await self._llm_provider.generate_json(prompt)
        types_list = result.get("types", [])
        valid_types = {"episodic", "semantic", "procedural", "relational",
                        "affective", "spatial", "social", "meta"}
        return [t for t in types_list if t in valid_types]

    async def _enforce_l2_sliding_window(self) -> dict:
        """L2 滑动窗口：按 session 限制记录数 + 按年龄淘汰。

        Returns:
            {"l2_session_evicted": n, "l2_age_evicted": n}
        """
        result = {"l2_session_evicted": 0, "l2_age_evicted": 0}

        l2_store = self._stores.get("short_term")
        if l2_store is None:
            return result

        max_records = self.config.l2_max_records_per_session
        max_age_hours = self.config.l2_max_age_hours
        now = datetime.now(timezone.utc)

        # Age-based eviction
        if max_age_hours is not None:
            offset = 0
            while True:
                batch = await l2_store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    age_hours = (now - r.created_at).total_seconds() / 3600
                    if age_hours > max_age_hours:
                        await l2_store.delete(r.memory_id)
                        await self._deindex_record(r.memory_id)
                        result["l2_age_evicted"] += 1
                offset += 100

        # Per-session capacity eviction (keep strongest)
        if max_records is not None:
            offset = 0
            sessions: dict[str, list] = {}
            while True:
                batch = await l2_store.list_all(limit=100, offset=offset)
                if not batch:
                    break
                for r in batch:
                    sessions.setdefault(r.session_id or "_default", []).append(r)
                offset += 100

            for records in sessions.values():
                if len(records) > max_records:
                    # Sort ascending, weakest first
                    records.sort(key=lambda r: r.strength * r.attention_weight)
                    to_evict = len(records) - max_records
                    for r in records[:to_evict]:
                        await l2_store.delete(r.memory_id)
                        await self._deindex_record(r.memory_id)
                        result["l2_session_evicted"] += 1

        return result

    def _build_stores(self) -> None:
        """根据配置构建各层存储引擎实例。"""
        for layer_name, cfg in self.config.stores.items():
            if isinstance(cfg, DictStoreConfig):
                self._stores[layer_name] = DictStore(cfg)
            elif isinstance(cfg, MySQLStoreConfig):
                self._stores[layer_name] = MySQLStore(cfg)
            elif isinstance(cfg, RedisStoreConfig):
                self._stores[layer_name] = RedisStore(cfg)
            elif isinstance(cfg, FileStoreConfig):
                self._stores[layer_name] = FileStore(cfg)
            elif isinstance(cfg, SensoryStoreConfig):
                self._stores[layer_name] = SensoryMemoryStore(cfg)
            elif isinstance(cfg, PostgresStoreConfig):
                self._stores[layer_name] = PostgresStore(cfg)

    def _build_indexes(self) -> None:
        """根据配置构建各层检索引擎实例。"""
        for layer_name, index_names in self.config.indexes.items():
            self._indexes[layer_name] = []
            for name in index_names:
                if name == "keyword":
                    self._indexes[layer_name].append(KeywordIndex())
                elif name == "temporal":
                    self._indexes[layer_name].append(TemporalIndex())
                elif name == "embedding":
                    cfg = self.config.embedding_index or EmbeddingIndexConfig()
                    from memoria.index.embedding_index import EmbeddingIndex
                    self._indexes[layer_name].append(EmbeddingIndex(cfg))

    def _build_policies(self) -> None:
        """根据配置构建策略引擎实例。"""
        for policy_name, cfg in self.config.policies.items():
            if isinstance(cfg, DecayPolicyConfig):
                self._policies[policy_name] = DecayPolicy(cfg)
            elif isinstance(cfg, ConsolidationPolicyConfig):
                from memoria.policy.consolidation import ConsolidationPolicy
                self._policies[policy_name] = ConsolidationPolicy(
                    cfg, llm_provider=self._llm_provider,
                )
            elif isinstance(cfg, RetentionPolicyConfig):
                from memoria.policy.retention import RetentionPolicy
                self._policies[policy_name] = RetentionPolicy(cfg)

    def _build_llm_provider(self):
        """从配置构建 LLM 提供者。优先级：MemoriaConfig.llm → None。"""
        llm_cfg = self.config.llm
        if llm_cfg is None or not llm_cfg.model:
            return None
        if llm_cfg.provider == "openai_compatible":
            from memoria.llm.openai_compatible import OpenAICompatibleLLMProvider
            return OpenAICompatibleLLMProvider(llm_cfg)
        return None

    def _build_embedding_provider(self):
        """从配置构建嵌入提供者。"""
        ecfg = self.config.embedding
        if ecfg is None or not ecfg.model:
            return None
        if ecfg.provider == "openai":
            from memoria.embedding.openai_provider import OpenAIEmbeddingProvider
            return OpenAIEmbeddingProvider(ecfg)
        elif ecfg.provider == "local":
            from memoria.embedding.local_provider import LocalEmbeddingProvider
            return LocalEmbeddingProvider(ecfg)
        return None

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

    @staticmethod
    def _apply_temporal_decay(
        records: list[MemoryRecord],
        score_map: dict[str, float],
        reference_time: "datetime",
        half_life_seconds: float = 259200.0,  # 3 days
    ) -> list[MemoryRecord]:
        """Apply temporal decay weighting to RRF scores (S2).

        Score *= exp(-|event_time - reference_time| / half_life)

        Records closer in time to reference_time get higher weight.
        Records without event_time retain their original score.
        """
        import math

        for r in records:
            if r.event_time is None:
                continue
            delta = abs((r.event_time - reference_time).total_seconds())
            decay = math.exp(-delta / half_life_seconds)
            old = score_map.get(r.memory_id, 0)
            score_map[r.memory_id] = old * decay

        return records

    @staticmethod
    def _aggregate_records(
        records: list[MemoryRecord],
        score_map: dict[str, float],
        field: str,
        result_limit: int,
    ) -> list[MemoryRecord]:
        """Aggregate records by a field and rank by session-level score (S3).

        For each group (e.g. session_id), compute:
            group_score = sum of top-5 individual scores in that group

        Returns records from top-ranked groups, respecting result_limit.
        Records within each group are sorted by individual score descending.
        """
        from collections import defaultdict

        # Group by field
        groups: dict[str, list[MemoryRecord]] = defaultdict(list)
        for r in records:
            key = getattr(r, field, None)
            if key:
                groups[key].append(r)

        if not groups:
            # No records have the field → fall back to score-based sort
            records.sort(key=lambda r: score_map.get(r.memory_id, 0), reverse=True)
            return records[:result_limit]

        # Score each group: max of top-5 individual scores (not sum —
        # answer sessions may have only 1-2 high-scoring messages)
        group_scores: dict[str, float] = {}
        for key, recs in groups.items():
            top_scores = sorted(
                [score_map.get(r.memory_id, 0) for r in recs], reverse=True
            )[:5]
            group_scores[key] = max(top_scores) if top_scores else 0.0

        # Sort groups by score
        sorted_groups = sorted(
            group_scores.items(), key=lambda x: x[1], reverse=True
        )

        # Collect records from top groups
        result: list[MemoryRecord] = []
        for key, _ in sorted_groups:
            recs = groups[key]
            recs.sort(key=lambda r: score_map.get(r.memory_id, 0), reverse=True)
            result.extend(recs)
            if len(result) >= result_limit:
                break

        return result[:result_limit]
