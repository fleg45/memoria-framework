"""v0.2.0 遗留功能测试。

Mock 测试（始终运行）：验证代码逻辑链路。
E2E 测试（需 --api-key）：验证真实 LLM 分类行为。
  pytest tests/test_v020_features.py --api-key=sk-xxx --api-base-url=https://api.deepseek.com/v1 --api-model=deepseek-chat
"""
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock

from memoria.config import (
    ConsolidationPolicyConfig,
    DictStoreConfig,
    EmbeddingIndexConfig,
    LLMConfig,
    MemoriaConfig,
)
from memoria.llm.base import AbstractLLMProvider
from memoria.llm.openai_compatible import OpenAICompatibleLLMProvider
from memoria.manager import MemoriaManager
from memoria.record import MemoryRecord
from memoria.store.dict_store import DictStore


# ═══════════════════════════════════════════════════════════════════════
# Feature 1: Type Auto-Classification — Mock
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_auto_classify_mock_episodic():
    """Mock LLM → episodic: 验证 _classify_types() 被调用且返回值正确传递到 record.types。"""
    mock_llm = AsyncMock(spec=AbstractLLMProvider)
    mock_llm.generate_json.return_value = {"types": ["episodic"]}

    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword"]},
    )
    manager = MemoriaManager(config)
    await manager.initialize()
    manager._llm_provider = mock_llm

    mid = await manager.store(
        "今天早上我去公园跑步，碰到了一个老朋友",
        layer="working",
        auto_classify=True,
        session_id="s1",
    )
    record = await manager._find_record(mid)
    assert record is not None
    assert "episodic" in record.types
    mock_llm.generate_json.assert_called_once()
    await manager.close()


@pytest.mark.asyncio
async def test_auto_classify_mock_procedural():
    """Mock LLM → procedural。"""
    mock_llm = AsyncMock(spec=AbstractLLMProvider)
    mock_llm.generate_json.return_value = {"types": ["procedural"]}

    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword"]},
    )
    manager = MemoriaManager(config)
    await manager.initialize()
    manager._llm_provider = mock_llm

    mid = await manager.store(
        "要安装Python包，先打开终端，然后运行 pip install package-name",
        layer="working",
        auto_classify=True,
        session_id="s1",
    )
    record = await manager._find_record(mid)
    assert "procedural" in record.types
    await manager.close()


@pytest.mark.asyncio
async def test_auto_classify_mock_no_llm_does_nothing():
    """无 LLM provider 时 auto_classify 不报错，types 保持 []。"""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword"]},
    )
    manager = MemoriaManager(config)
    await manager.initialize()

    mid = await manager.store("一段普通文本", layer="working", auto_classify=True, session_id="s1")
    record = await manager._find_record(mid)
    assert record.types == []
    await manager.close()


@pytest.mark.asyncio
async def test_auto_classify_mock_explicit_types_override():
    """显式传入 types 时优先使用，不调用 LLM。"""
    mock_llm = AsyncMock(spec=AbstractLLMProvider)
    mock_llm.generate_json.return_value = {"types": ["episodic"]}

    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword"]},
    )
    manager = MemoriaManager(config)
    await manager.initialize()
    manager._llm_provider = mock_llm

    mid = await manager.store("今天天气不错", layer="working", types=["meta"], auto_classify=True, session_id="s1")
    record = await manager._find_record(mid)
    assert record.types == ["meta"]
    mock_llm.generate_json.assert_not_called()
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# Feature 1: Type Auto-Classification — E2E (需 --api-key)
# ═══════════════════════════════════════════════════════════════════════


def _build_e2e_llm_config(e2e_api_key, e2e_api_base_url, e2e_api_model):
    """用 pytest 命令行参数构建 LLMConfig。"""
    return LLMConfig(
        model=e2e_api_model,
        api_key=e2e_api_key,
        base_url=e2e_api_base_url,
    )


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key')")
async def test_auto_classify_e2e_episodic(e2e_api_key, e2e_api_base_url, e2e_api_model):
    """真实 LLM 分类：个人经历 → episodic。"""
    llm_cfg = _build_e2e_llm_config(e2e_api_key, e2e_api_base_url, e2e_api_model)
    config = MemoriaConfig(
        llm=llm_cfg,
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword"]},
    )
    manager = MemoriaManager(config)
    await manager.initialize()

    mid = await manager.store("今天早上我去公园跑步，碰到了一个老朋友", layer="working", auto_classify=True, session_id="s1")
    record = await manager._find_record(mid)
    assert record is not None
    assert "episodic" in record.types
    assert len(record.types) >= 1
    await manager.close()


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key')")
async def test_auto_classify_e2e_procedural(e2e_api_key, e2e_api_base_url, e2e_api_model):
    """真实 LLM 分类：操作步骤 → procedural。"""
    llm_cfg = _build_e2e_llm_config(e2e_api_key, e2e_api_base_url, e2e_api_model)
    config = MemoriaConfig(llm=llm_cfg, stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    mid = await manager.store("要安装Python包，先打开终端，然后运行 pip install package-name", layer="working", auto_classify=True, session_id="s1")
    record = await manager._find_record(mid)
    assert "procedural" in record.types
    await manager.close()


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key')")
async def test_auto_classify_e2e_explicit_types_override(e2e_api_key, e2e_api_base_url, e2e_api_model):
    """真实 LLM 存在时，显式 types 仍优先。"""
    llm_cfg = _build_e2e_llm_config(e2e_api_key, e2e_api_base_url, e2e_api_model)
    config = MemoriaConfig(llm=llm_cfg, stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    mid = await manager.store("今天天气不错", layer="working", types=["meta"], auto_classify=True, session_id="s1")
    record = await manager._find_record(mid)
    assert record.types == ["meta"]
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# LLM Consolidation — E2E (需 --api-key)
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key')")
async def test_llm_consolidation_e2e(e2e_api_key, e2e_api_base_url, e2e_api_model):
    """真实 LLM 整合：3 条 L2 记录 → 1 条 L3 摘要。验证 LLM 摘要不是简单文本拼接。"""
    from memoria.policy.consolidation import ConsolidationPolicy

    llm_cfg = _build_e2e_llm_config(e2e_api_key, e2e_api_base_url, e2e_api_model)
    llm_provider = OpenAICompatibleLLMProvider(llm_cfg)

    l3_store = DictStore(DictStoreConfig(ttl_seconds=0))
    await l3_store.initialize()

    policy_config = ConsolidationPolicyConfig(consolidation_delay_hours=0, importance_threshold=0.3, use_llm_for_summary=True)
    policy = ConsolidationPolicy(policy_config, l3_store=l3_store, llm_provider=llm_provider)

    now = datetime.now(timezone.utc)
    r1 = MemoryRecord(content="用户今天上午学习了Python异步编程，遇到了asyncio.gather的并发问题", layer="short_term", types=["episodic"], lifecycle="recorded", importance=0.6, session_id="s1", owner_id="u1", created_at=now)
    r2 = MemoryRecord(content="用户成功修复了bug，理解了asyncio.gather的使用方式和错误处理", layer="short_term", types=["episodic"], lifecycle="recorded", importance=0.7, session_id="s1", owner_id="u1", created_at=now)
    r3 = MemoryRecord(content="用户表示喜欢用类型注解配合asyncio写异步代码", layer="short_term", types=["episodic"], lifecycle="recorded", importance=0.5, session_id="s1", owner_id="u1", created_at=now)

    await policy.evaluate_batch([r1, r2, r3])

    l3_records = await l3_store.list_all(limit=10, offset=0)
    assert len(l3_records) == 1
    consolidated = l3_records[0]
    assert consolidated.layer == "long_term"
    assert consolidated.source == "consolidation"
    assert len(consolidated.consolidated_from) == 3
    assert " | " not in consolidated.summary  # 证明经过了 LLM，不是 _simple_summary
    assert "python" in consolidated.summary.lower() or "Python" in consolidated.summary or "asyncio" in consolidated.summary.lower()
    assert r1.lifecycle == "consolidated"
    assert r2.lifecycle == "consolidated"
    assert r3.lifecycle == "consolidated"
    await l3_store.close()


# ═══════════════════════════════════════════════════════════════════════
# Feature 3: EmbeddingIndex Text Query
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_embedding_index_text_query_mocked():
    """文本 query → embed([query]) → 向量检索。"""
    from memoria.embedding.base import AbstractEmbeddingProvider

    mock_emb = AsyncMock(spec=AbstractEmbeddingProvider)
    mock_emb.dimension = 4
    mock_emb.embed.return_value = [[0.99, 0.01, 0.5, 0.3]]

    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["embedding"]},
        embedding_index=EmbeddingIndexConfig(mode="numpy", dimension=4),
    )
    manager = MemoriaManager(config)
    await manager.initialize()
    manager._embedding_provider = mock_emb

    vec = [0.9, 0.0, 0.5, 0.3]
    r = MemoryRecord(content="人工智能正在改变世界", layer="working", content_size_bytes=100, strength=0.8, embedding=vec)
    await manager._stores["working"].insert(r)
    await manager._index_record(r)

    results = await manager.recall("AI technology", layers=["working"], limit=5)
    assert len(results) >= 1
    mock_emb.embed.assert_called_once_with(["AI technology"])
    await manager.close()


@pytest.mark.asyncio
async def test_embedding_index_no_provider_graceful():
    """无 embedding provider 时文本 query 不崩溃，返回空。"""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["embedding"]},
        embedding_index=EmbeddingIndexConfig(mode="numpy", dimension=4),
    )
    manager = MemoriaManager(config)
    await manager.initialize()

    results = await manager.recall("test query", layers=["working"], limit=5)
    assert results == []
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# Feature 2: Type Routing
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_type_routing_prefers_embedding_for_semantic():
    """enable_type_routing 时 types 参数同时负责路由权重和结果过滤。"""
    config = MemoriaConfig(
        enable_type_routing=True,
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": ["keyword", "embedding"]},
        embedding_index=EmbeddingIndexConfig(mode="numpy", dimension=4),
    )
    manager = MemoriaManager(config)
    await manager.initialize()

    for i, (content, types_val) in enumerate([
        ("Python async编程教程", ["semantic"]),
        ("今天和朋友吃了顿饭", ["episodic"]),
        ("pip install 步骤", ["procedural"]),
    ]):
        r = MemoryRecord(content=content, layer="working", types=types_val,
                         content_size_bytes=100, strength=0.5,
                         embedding=[float((i + j) % 10) / 10 for j in range(4)])
        await manager._stores["working"].insert(r)
        await manager._index_record(r)

    # types=["semantic"]: routing boosts embedding index, filtering includes only semantic
    results = await manager.recall("Python async", types=["semantic"], layers=["working"], limit=5)
    assert len(results) >= 1
    assert all("semantic" in r.types for r in results)  # filter works

    # Verify procedural record excluded by type filter
    procedural_results = await manager.recall("pip", types=["semantic"], layers=["working"], limit=5)
    assert all("procedural" not in r.types for r in procedural_results)

    # Routing OFF: same query should still filter correctly
    manager.config.enable_type_routing = False
    results_off = await manager.recall("Python async", types=["semantic"], layers=["working"], limit=5)
    assert len(results_off) == len(results)  # Same set, different internal weighting
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# Feature 4: L2 Sliding Window
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_l2_sliding_window_age_eviction():
    """超出 l2_max_age_hours 的记录应被淘汰。"""
    config = MemoriaConfig(l2_max_age_hours=1.0, l2_max_records_per_session=None, stores={"short_term": DictStoreConfig(ttl_seconds=0)}, indexes={"short_term": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    old_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    for i in range(5):
        r = MemoryRecord(content=f"old {i}", layer="short_term", content_size_bytes=100, strength=0.5, created_at=old_time, lifecycle="recorded")
        await manager._stores["short_term"].insert(r)

    result = await manager.maintenance()
    assert result["l2_age_evicted"] == 5
    assert await manager._stores["short_term"].count() == 0
    await manager.close()


@pytest.mark.asyncio
async def test_l2_sliding_window_session_capacity():
    """session 内超出 l2_max_records_per_session 时淘汰最弱的。"""
    config = MemoriaConfig(l2_max_age_hours=None, l2_max_records_per_session=3, stores={"short_term": DictStoreConfig(ttl_seconds=0)}, indexes={"short_term": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    now = datetime.now(timezone.utc)
    for i in range(6):
        r = MemoryRecord(content=f"rec {i}", layer="short_term", strength=0.1 + i * 0.15, attention_weight=0.5, content_size_bytes=100, session_id="s1", created_at=now, lifecycle="recorded")
        await manager._stores["short_term"].insert(r)

    result = await manager.maintenance()
    assert result["l2_session_evicted"] == 3

    remaining = await manager._stores["short_term"].list_all(limit=10, offset=0)
    strengths = {r.strength for r in remaining}
    assert 0.1 not in strengths
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# Feature 5: Pipeline Cache
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_pipeline_profile_cached():
    """UserProfile 首次计算后缓存，二次调用返回同一对象。"""
    config = MemoriaConfig(stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    r = MemoryRecord(content="用户偏好Python编程 visual creative detail-oriented", layer="working", types=["social"], content_size_bytes=100, strength=0.5, session_id="s1", owner_id="u1")
    await manager._stores["working"].insert(r)

    profile1 = await manager._pipeline_profile(session_id="s1", owner_id="u1")
    assert "detail-oriented" in profile1.traits
    assert "profile:s1:u1" in manager._pipeline_cache

    profile2 = await manager._pipeline_profile(session_id="s1", owner_id="u1")
    assert profile2 is profile1
    await manager.close()


@pytest.mark.asyncio
async def test_pipeline_emotion_cooldown():
    """情绪管线每 5 次调用才重新计算。"""
    config = MemoriaConfig(stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    r = MemoryRecord(content="happy", layer="working", types=["affective"], affective_valence=0.8, affective_arousal=0.7, content_size_bytes=100, strength=0.5, session_id="s1")
    await manager._stores["working"].insert(r)

    state1 = await manager._pipeline_emotion(session_id="s1")
    assert state1.dominant_emotion in ("excited", "happy")

    for _ in range(3):
        state = await manager._pipeline_emotion(session_id="s1")
        assert state.valence == state1.valence

    state5 = await manager._pipeline_emotion(session_id="s1")
    assert state5.valence == state1.valence
    await manager.close()


# ═══════════════════════════════════════════════════════════════════════
# Emotion Word Detection
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_emotion_word_detection_triggers_recalculation():
    """query 含情绪词时跳过 cooldown 强制重算。"""
    config = MemoriaConfig(stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    r = MemoryRecord(content="neutral", layer="working", types=["affective"], affective_valence=0.0, affective_arousal=0.5, content_size_bytes=100, strength=0.5, session_id="s1")
    await manager._stores["working"].insert(r)

    state1 = await manager._pipeline_emotion(session_id="s1", query="今天很开心")
    assert state1.dominant_emotion == "neutral"

    r2 = MemoryRecord(content="今天特别开心！", layer="working", types=["affective"], affective_valence=0.9, affective_arousal=0.8, content_size_bytes=100, strength=0.5, session_id="s1")
    await manager._stores["working"].insert(r2)

    state2 = await manager._pipeline_emotion(session_id="s1", query="我很生气")
    assert state2.valence != state1.valence
    assert state2.sample_count >= 1
    await manager.close()


@pytest.mark.asyncio
async def test_emotion_word_absent_no_forced_recalc():
    """无情绪词时 cooldown 正常生效。"""
    config = MemoriaConfig(stores={"working": DictStoreConfig(ttl_seconds=0)}, indexes={"working": ["keyword"]})
    manager = MemoriaManager(config)
    await manager.initialize()

    r = MemoryRecord(content="neutral", layer="working", types=["affective"], affective_valence=0.0, affective_arousal=0.5, content_size_bytes=100, strength=0.5, session_id="s1")
    await manager._stores["working"].insert(r)

    state1 = await manager._pipeline_emotion(session_id="s1", query="普通文本")
    assert "emotion:s1" in manager._pipeline_cache

    state2 = await manager._pipeline_emotion(session_id="s1", query="还是普通文本")
    assert state2 is state1
    await manager.close()
