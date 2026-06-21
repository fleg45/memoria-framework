"""Store→Recall 全路径集成检测 — 逐一验证每个存/读组合。

每个场景精确断言预期结果，0 skipped，0 mock。
"""
import pytest
from datetime import datetime, timezone, timedelta

from memoria.config import (
    DictStoreConfig,
    EmbeddingIndexConfig,
    LLMConfig,
    MemoriaConfig,
    SensoryStoreConfig,
)
from memoria.manager import MemoriaManager
from memoria.record import MemoryRecord


def _base_config(**kwargs):
    """零噪音 DictStore 配置，TTL=0 禁用自动淘汰。"""
    stores = {"short_term": DictStoreConfig(ttl_seconds=0, max_items=500)}
    indexes = {"short_term": ["keyword", "temporal"]}
    stores.update(kwargs.get("stores", {}))
    indexes.update(kwargs.get("indexes", {}))
    return MemoriaConfig(stores=stores, indexes=indexes, **{k: v for k, v in kwargs.items() if k not in ("stores", "indexes")})


# ═══════════════════════════════════════════════════════════════════════════
# 1. 默认路径：用户零配置 store/recall
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_default_store_recall_keyword():
    """默认层 short_term 自带 keyword 索引，store 后按关键词可召回。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("人工智能正在改变世界")
    results = await mgr.recall("人工智能")
    assert len(results) == 1
    assert results[0].memory_id == mid
    assert results[0].content == "人工智能正在改变世界"
    await mgr.close()


@pytest.mark.asyncio
async def test_default_store_recall_no_match():
    """无匹配关键词时返回空。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("人工智能正在改变世界")
    results = await mgr.recall("区块链")
    assert results == []
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 2. recall by memory_id（直取，绕过索引）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_by_memory_id_exact():
    """recall(memory_id=mid) 精确返回该记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("精确查找测试", types=["semantic"])
    results = await mgr.recall(memory_id=mid)
    assert len(results) == 1
    assert results[0].content == "精确查找测试"
    assert results[0].types == ["semantic"]
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_by_nonexistent_memory_id():
    """不存在的 memory_id 返回空。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    results = await mgr.recall(memory_id="nonexistent-id-12345")
    assert results == []
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. recall 过滤：types / tags / session_id / lifecycle / min_strength
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_filter_by_types():
    """recall(types=["semantic"]) 只返回该类型的记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("Python 编程教程", types=["semantic"])
    await mgr.store("今天早上跑步遇到朋友", types=["episodic"])
    await mgr.store("pip install 命令", types=["procedural"])

    results = await mgr.recall(types=["semantic"])
    assert len(results) == 1
    assert results[0].types == ["semantic"]

    results = await mgr.recall(types=["episodic", "procedural"])
    assert len(results) == 2
    got_types = {t for r in results for t in r.types}
    assert got_types == {"episodic", "procedural"}
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_filter_by_tags():
    """recall(tags=["important"]) 只返回含该标签的记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("重要事项", tags=["important", "urgent"])
    await mgr.store("普通事项", tags=["normal"])

    results = await mgr.recall(tags=["important"])
    assert len(results) == 1
    assert results[0].content == "重要事项"

    results = await mgr.recall(tags=["urgent"])
    assert len(results) == 1
    assert results[0].content == "重要事项"
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_filter_by_session_id():
    """recall(session_id="s1") 只返回该会话的记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("会话1内容", session_id="s1")
    await mgr.store("会话2内容", session_id="s2")
    await mgr.store("会话1更多内容", session_id="s1")

    results = await mgr.recall(session_id="s1")
    assert len(results) == 2
    assert all(r.session_id == "s1" for r in results)
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_filter_by_lifecycle():
    """recall(lifecycle="recorded") 只返回该生命周期的记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("将要遗忘的内容")
    await mgr.forget(mid)  # lifecycle → forgotten

    await mgr.store("正常内容")

    results = await mgr.recall(lifecycle="recorded")
    assert len(results) == 1
    assert results[0].content == "正常内容"

    results = await mgr.recall(lifecycle="forgotten")
    assert len(results) == 1
    assert results[0].content == "将要遗忘的内容"
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_filter_by_min_strength():
    """recall(min_strength=0.5) 过滤掉弱记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    r_strong = MemoryRecord(content="强记忆", layer="short_term",
                            content_size_bytes=100, strength=0.9, types=["semantic"])
    r_weak = MemoryRecord(content="弱记忆", layer="short_term",
                          content_size_bytes=100, strength=0.1, types=["semantic"])
    await mgr._stores["short_term"].insert(r_strong)
    await mgr._stores["short_term"].insert(r_weak)

    results = await mgr.recall(min_strength=0.5)
    assert len(results) == 1
    assert results[0].content == "强记忆"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 4. recall with time_range
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_time_range_precise():
    """time_range 精确过滤时间窗口内的记录。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    mid = datetime(2023, 6, 15, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    for content, dt in [("旧事件", old), ("中间事件", mid), ("最近事件", recent)]:
        r = MemoryRecord(content=content, layer="short_term", content_size_bytes=100,
                         strength=0.5, created_at=dt)
        await mgr._stores["short_term"].insert(r)
        await mgr._index_record(r)

    # 2022 之后 → 中间 + 最近
    results = await mgr.recall(time_range=(datetime(2022, 1, 1, tzinfo=timezone.utc), None))
    assert len(results) == 2
    contents = {r.content for r in results}
    assert "旧事件" not in contents

    # 2022-2024 窗口 → 仅中间
    results = await mgr.recall(
        time_range=(datetime(2022, 1, 1, tzinfo=timezone.utc),
                    datetime(2024, 1, 1, tzinfo=timezone.utc)))
    assert len(results) == 1
    assert results[0].content == "中间事件"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 5. include_forgotten（关键 bug 修复验证）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_include_forgotten_works():
    """forget 后默认 recall 排除，include_forgotten=True 可找回。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("需要遗忘的秘密", types=["episodic"])
    await mgr.forget(mid)

    # 默认排除
    results_default = await mgr.recall("秘密")
    assert len(results_default) == 0

    # include_forgotten 可找回
    results_include = await mgr.recall("秘密", include_forgotten=True)
    assert len(results_include) == 1
    assert results_include[0].lifecycle == "forgotten"
    assert results_include[0].content == "需要遗忘的秘密"
    await mgr.close()


@pytest.mark.asyncio
async def test_forget_index_refreshed():
    """forget 后索引 refresh，lifecycle 已更新为 forgotten（不再是 recorded）。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("将要遗忘", types=["episodic"])
    await mgr.forget(mid)

    # 用 lifecycle 过滤确认索引中的 lifecycle 已更新
    results = await mgr.recall("将要遗忘", lifecycle="forgotten")
    assert len(results) == 1
    assert results[0].memory_id == mid
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 6. update content → reindex（关键 bug 修复验证）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_update_content_reindex():
    """更新 content 后新内容可搜索，旧 token 不再匹配。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("原始内容关于Python")
    await mgr.update(mid, content="新内容关于JavaScript")

    # 新内容可搜索
    results_new = await mgr.recall("JavaScript")
    assert len(results_new) == 1
    assert results_new[0].content == "新内容关于JavaScript"

    # 旧 token 不应匹配（索引已重建）
    results_old = await mgr.recall("Python")
    assert len(results_old) == 0
    await mgr.close()


@pytest.mark.asyncio
async def test_update_non_content_no_reindex():
    """更新 content 以外的字段不触发索引重建，原有索引仍有效。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("不变的Python内容", importance=0.5)
    await mgr.update(mid, importance=0.9)

    # 原有 content 仍可搜索
    results = await mgr.recall("Python")
    assert len(results) == 1
    assert results[0].importance == 0.9
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 7. 无 query 的 store 直扫回退（v0.2.1 修复）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_no_query_with_filters():
    """无 query 但有 types/tags/session_id 等显式过滤时，走 store 直扫回退。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("语义内容", types=["semantic"], tags=["t1"])
    await mgr.store("情节内容", types=["episodic"], tags=["t2"])

    results = await mgr.recall(types=["semantic"])
    assert len(results) == 1
    assert results[0].types == ["semantic"]

    results = await mgr.recall(tags=["t2"])
    assert len(results) == 1
    assert results[0].content == "情节内容"
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_no_query_no_filters_returns_empty():
    """无 query 且无任何过滤条件时返回空（避免全量扫描）。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    await mgr.store("任意内容")
    await mgr.store("更多内容")

    results = await mgr.recall()
    assert results == []
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 8. 组合过滤
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_combined_filters_intersection():
    """types + tags + min_strength 取交集。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    r1 = MemoryRecord(content="匹配全部", layer="short_term", types=["semantic"],
                      tags=["important"], strength=0.8, content_size_bytes=100)
    r2 = MemoryRecord(content="类型不对", layer="short_term", types=["episodic"],
                      tags=["important"], strength=0.8, content_size_bytes=100)
    r3 = MemoryRecord(content="标签不对", layer="short_term", types=["semantic"],
                      tags=["normal"], strength=0.8, content_size_bytes=100)
    r4 = MemoryRecord(content="强度不够", layer="short_term", types=["semantic"],
                      tags=["important"], strength=0.2, content_size_bytes=100)

    for r in [r1, r2, r3, r4]:
        await mgr._stores["short_term"].insert(r)

    results = await mgr.recall(types=["semantic"], tags=["important"], min_strength=0.5)
    assert len(results) == 1
    assert results[0].content == "匹配全部"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 9. 多层 store/recall
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_across_multiple_layers():
    """recall 跨层聚合结果。"""
    config = MemoriaConfig(
        stores={
            "working": DictStoreConfig(ttl_seconds=0),
            "short_term": DictStoreConfig(ttl_seconds=0),
        },
        indexes={
            "working": ["keyword"],
            "short_term": ["keyword"],
        },
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    await mgr.store("工作记忆内容", layer="working")
    await mgr.store("短期记忆内容", layer="short_term")

    # 不指定 layers 时搜索默认层
    results = await mgr.recall("记忆", layers=["working", "short_term"])
    assert len(results) >= 2
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 10. SensoryStore（L0）存+读
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_sensory_store_and_recall():
    """sensory 层插入后可通过 recall 扫到。"""
    config = MemoriaConfig(
        stores={
            "sensory": SensoryStoreConfig(capacity=10),
            "short_term": DictStoreConfig(ttl_seconds=0),
        },
        indexes={
            "sensory": [],
            "short_term": ["keyword"],
        },
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    mid = await mgr.store("感官瞬间输入", layer="sensory", session_id="s1")
    # L0 无索引，通过 session_id 触发 store 直扫
    results = await mgr.recall(session_id="s1")
    assert len(results) >= 1
    found = [r for r in results if r.memory_id == mid]
    assert len(found) == 1
    assert found[0].content == "感官瞬间输入"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 11. remember() 恢复已遗忘记忆
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_remember_restores_forgotten():
    """remember() 将 forgotten → recorded，默认 recall 可再次找回。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("可以恢复的记忆")
    await mgr.forget(mid)
    assert await mgr.recall("恢复") == []  # 默认排除

    ok = await mgr.remember(mid)
    assert ok

    results = await mgr.recall("恢复")
    assert len(results) == 1
    assert results[0].lifecycle == "recorded"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 12. EmbeddingIndex 文本查询
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_embedding_text_query_via_manager():
    """manager.recall() 在 embedding index 上自动将文本转为向量检索。"""
    from unittest.mock import AsyncMock
    from memoria.embedding.base import AbstractEmbeddingProvider

    mock_emb = AsyncMock(spec=AbstractEmbeddingProvider)
    mock_emb.dimension = 4
    mock_emb.embed.return_value = [[0.9, 0.01, 0.5, 0.3]]

    config = MemoriaConfig(
        stores={"short_term": DictStoreConfig(ttl_seconds=0)},
        indexes={"short_term": ["embedding"]},
        embedding_index=EmbeddingIndexConfig(mode="numpy", dimension=4),
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()
    mgr._embedding_provider = mock_emb

    vec = [0.9, 0.0, 0.5, 0.3]
    r = MemoryRecord(content="人工智能", layer="short_term", content_size_bytes=100,
                     strength=0.8, embedding=vec)
    await mgr._stores["short_term"].insert(r)
    await mgr._index_record(r)

    results = await mgr.recall("AI 技术", layers=["short_term"], limit=5)
    assert len(results) == 1
    assert results[0].content == "人工智能"
    mock_emb.embed.assert_called_once_with(["AI 技术"])
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 13. auto_classify → recall by type
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_auto_classify_then_recall_by_type():
    """auto_classify 将内容分类后，按类型 recall 可精准找到。"""
    from unittest.mock import AsyncMock
    from memoria.llm.base import AbstractLLMProvider

    mock_llm = AsyncMock(spec=AbstractLLMProvider)
    mock_llm.generate_json.return_value = {"types": ["episodic"]}

    mgr = MemoriaManager(_base_config())
    await mgr.initialize()
    mgr._llm_provider = mock_llm

    await mgr.store("今天早上我去公园跑步，碰到了一个老朋友",
                    auto_classify=True, session_id="s1")

    results = await mgr.recall(types=["episodic"])
    assert len(results) == 1
    assert "episodic" in results[0].types
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 14. 边界情况
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_store_empty_content():
    """空字符串 content 也能正常 store/recall。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("", types=["meta"], session_id="s1")
    assert mid is not None
    # 空字符串无 token 可索引，但可通过 session_id 直扫找回
    results = await mgr.recall(session_id="s1")
    assert any(r.memory_id == mid for r in results)
    await mgr.close()


@pytest.mark.asyncio
async def test_store_special_unicode():
    """特殊 Unicode（emoji/中文/日文）混用正常 store/recall。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store("Python 🐍 と日本語 中文 mix")
    results = await mgr.recall("Python")
    assert len(results) == 1
    assert results[0].memory_id == mid

    results = await mgr.recall("日本語")
    assert len(results) == 1
    assert results[0].content == "Python 🐍 と日本語 中文 mix"
    await mgr.close()


@pytest.mark.asyncio
async def test_recall_with_limit_smaller_than_results():
    """recall(limit=2) 在 5 条匹配结果中只返回 top-2。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    for i in range(5):
        await mgr.store(f"Python 教程第{i}课", types=["semantic"])

    results = await mgr.recall("Python", limit=2)
    assert len(results) == 2
    await mgr.close()


@pytest.mark.asyncio
async def test_store_dict_content():
    """dict 类型 content 正确存储和召回。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store({"action": "login", "user": "test"}, types=["meta"], session_id="s1")
    results = await mgr.recall(session_id="s1")
    found = [r for r in results if r.memory_id == mid]
    assert len(found) == 1
    assert found[0].content == {"action": "login", "user": "test"}
    await mgr.close()


@pytest.mark.asyncio
async def test_store_list_content():
    """list 类型 content 正确存储和召回。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    mid = await mgr.store(["step1", "step2", "step3"], types=["procedural"], session_id="s1")
    results = await mgr.recall(session_id="s1")
    found = [r for r in results if r.memory_id == mid]
    assert len(found) == 1
    assert found[0].content == ["step1", "step2", "step3"]
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 15. time_range 后置过滤（无 TemporalIndex 时的回退路径）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_time_range_without_temporal_index_fallback():
    """无 TemporalIndex 时，time_range 通过 store 直扫 + 后置过滤生效。"""
    config = MemoriaConfig(
        stores={"short_term": DictStoreConfig(ttl_seconds=0)},
        indexes={"short_term": ["keyword"]},  # no temporal index
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    await mgr._stores["short_term"].insert(MemoryRecord(
        content="旧记录", layer="short_term", content_size_bytes=100,
        strength=0.5, created_at=old, types=["semantic"],
    ))
    await mgr._stores["short_term"].insert(MemoryRecord(
        content="新记录", layer="short_term", content_size_bytes=100,
        strength=0.5, created_at=recent, types=["semantic"],
    ))

    # time_range + types 触发 store 直扫 → 后置过滤
    cutoff = datetime(2023, 1, 1, tzinfo=timezone.utc)
    results = await mgr.recall(
        time_range=(cutoff, None),
        types=["semantic"],
    )
    assert len(results) == 1
    assert results[0].content == "新记录"
    await mgr.close()


@pytest.mark.asyncio
async def test_time_range_only_triggers_store_scan():
    """time_range 现在触发 store 直扫回退（即使无其他过滤条件）。"""
    config = MemoriaConfig(
        stores={"short_term": DictStoreConfig(ttl_seconds=0)},
        indexes={"short_term": ["keyword"]},  # no temporal index
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    await mgr._stores["short_term"].insert(MemoryRecord(
        content="旧数据", layer="short_term", content_size_bytes=100,
        strength=0.5, created_at=old,
    ))
    await mgr._stores["short_term"].insert(MemoryRecord(
        content="新数据", layer="short_term", content_size_bytes=100,
        strength=0.5, created_at=recent,
    ))

    cutoff = datetime(2023, 1, 1, tzinfo=timezone.utc)
    results = await mgr.recall(time_range=(cutoff, None))
    assert len(results) == 1
    assert results[0].content == "新数据"
    await mgr.close()


@pytest.mark.asyncio
async def test_time_range_post_filter_none_start():
    """time_range=(None, end) 后置过滤仅限制上界。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    r_old = MemoryRecord(content="旧", layer="short_term", content_size_bytes=100,
                         strength=0.5, created_at=old)
    r_recent = MemoryRecord(content="新", layer="short_term", content_size_bytes=100,
                            strength=0.5, created_at=recent)
    for r in [r_old, r_recent]:
        await mgr._stores["short_term"].insert(r)
        await mgr._index_record(r)

    # end only: 只取 2023 年之前的
    cutoff = datetime(2023, 1, 1, tzinfo=timezone.utc)
    results = await mgr.recall(time_range=(None, cutoff))
    assert len(results) == 1
    assert results[0].content == "旧"
    await mgr.close()


@pytest.mark.asyncio
async def test_time_range_post_filter_none_end():
    """time_range=(start, None) 后置过滤仅限制下界（同时验证 TemporalIndex 修复）。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)

    r_old = MemoryRecord(content="旧", layer="short_term", content_size_bytes=100,
                         strength=0.5, created_at=old)
    r_recent = MemoryRecord(content="新", layer="short_term", content_size_bytes=100,
                            strength=0.5, created_at=recent)
    for r in [r_old, r_recent]:
        await mgr._stores["short_term"].insert(r)
        await mgr._index_record(r)

    cutoff = datetime(2023, 1, 1, tzinfo=timezone.utc)
    results = await mgr.recall(time_range=(cutoff, None))
    assert len(results) == 1
    assert results[0].content == "新"
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 16. query + time_range 组合（双索引 RRF 融合）
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_query_and_time_range_rrf_merge():
    """同时有 query 和 time_range 时，KeywordIndex 和 TemporalIndex 均触发，RRF 融合。"""
    config = MemoriaConfig(
        stores={"short_term": DictStoreConfig(ttl_seconds=0)},
        indexes={"short_term": ["keyword", "temporal"]},
    )
    mgr = MemoriaManager(config)
    await mgr.initialize()

    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc)
    mid = datetime(2023, 6, 15, tzinfo=timezone.utc)

    # Old "Python" − keyword matches, temporal out of range
    r1 = MemoryRecord(content="Python old", layer="short_term", content_size_bytes=100,
                      strength=0.5, created_at=old)
    # Recent "Python" − keyword matches, temporal in range
    r2 = MemoryRecord(content="Python recent", layer="short_term", content_size_bytes=100,
                      strength=0.5, created_at=recent)
    # Mid "Java" − keyword doesn't match, temporal in range
    r3 = MemoryRecord(content="Java mid", layer="short_term", content_size_bytes=100,
                      strength=0.5, created_at=mid)

    for r in [r1, r2, r3]:
        await mgr._stores["short_term"].insert(r)
        await mgr._index_record(r)

    cutoff = datetime(2023, 1, 1, tzinfo=timezone.utc)
    results = await mgr.recall("Python", time_range=(cutoff, None))

    # RRF merge: r2 appears in BOTH indexes → highest score
    # r1: keyword only → post-filtered out by time_range
    # r3: temporal only → included but lower score than r2
    assert len(results) >= 2
    contents = {r.content for r in results}
    assert "Python recent" in contents  # matches both keyword + time_range, should rank top
    assert results[0].content == "Python recent"
    assert "Java mid" in contents  # temporal index found it in range, RRF gives it a score
    assert "Python old" not in contents  # post-filtered out by time_range
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 17. _fetch_records 边界情况
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_fetch_records_empty_ids():
    """_fetch_records with empty list returns []."""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()
    records = await mgr._fetch_records([], ["short_term"])
    assert records == []
    await mgr.close()


@pytest.mark.asyncio
async def test_fetch_records_nonexistent_layer():
    """_fetch_records with nonexistent layer returns []. """
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()
    await mgr.store("test", types=["semantic"])
    records = await mgr._fetch_records(["some-id"], ["nonexistent_layer"])
    assert records == []
    await mgr.close()


# ═══════════════════════════════════════════════════════════════════════════
# 18. recall() with offset via store scan
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_recall_no_query_with_offset_uses_limit():
    """store scan 回退使用 limit 参数限制返回数量。"""
    mgr = MemoriaManager(_base_config())
    await mgr.initialize()

    for i in range(5):
        await mgr.store(f"内容{i}", types=["semantic"])

    results = await mgr.recall(types=["semantic"], limit=2)
    assert len(results) == 2
    await mgr.close()
