import pytest
from datetime import datetime, timezone, timedelta
from memoria.record import MemoryRecord
from memoria.policy.decay import DecayPolicy


@pytest.mark.asyncio
async def test_decay_fresh():
    dp = DecayPolicy()
    r = MemoryRecord(content="fresh", importance=0.8, strength=0.8)
    result = await dp.evaluate(r)
    assert result.strength > 0.75


@pytest.mark.asyncio
async def test_decay_one_half_life():
    dp = DecayPolicy()
    seven_days = datetime.now(timezone.utc) - timedelta(days=7)
    r = MemoryRecord(
        content="old",
        importance=0.8,
        strength=0.8,
        created_at=seven_days,
        half_life_hours=168,
    )
    result = await dp.evaluate(r)
    assert 0.38 < result.strength < 0.42  # ~0.4 = 0.8 * 0.5


@pytest.mark.asyncio
async def test_decay_forgotten():
    dp = DecayPolicy()
    old = datetime.now(timezone.utc) - timedelta(days=60)
    r = MemoryRecord(
        content="very old",
        importance=0.5,
        strength=0.5,
        created_at=old,
        half_life_hours=168,
    )
    result = await dp.evaluate(r)
    assert result.lifecycle == "forgotten"
    assert result.strength < 0.1


@pytest.mark.asyncio
async def test_decay_recall_bonus():
    dp = DecayPolicy()
    seven_days = datetime.now(timezone.utc) - timedelta(days=7)
    r = MemoryRecord(
        content="recalled",
        importance=0.5,
        strength=0.5,
        created_at=seven_days,
        access_count=10,
    )
    result = await dp.evaluate(r)
    # recall_bonus = min(10 * 0.05, 0.3) = 0.3
    # base ~0.25, total ~0.55
    assert result.strength > 0.45


@pytest.mark.asyncio
async def test_decay_batch_interference():
    from memoria.config import DecayPolicyConfig
    dp = DecayPolicy(DecayPolicyConfig(interference_enabled=True, interference_density_threshold=2))
    records = []
    for i in range(10):
        r = MemoryRecord(
            content=f"item {i}",
            types=["semantic"],
            importance=0.5,
            strength=0.5,
        )
        records.append(r)

    # 单条评估无干扰惩罚，先记录 strength（之后 evaluate_batch 会覆盖同一对象）
    single = await dp.evaluate(records[0])
    single_strength = single.strength

    # 批量评估：10 条同类型 > 阈值 2，触发干扰惩罚
    results = await dp.evaluate_batch(records)
    batch_strength = results[0].strength

    # 单条评估 strength 应高于批量（因无干扰惩罚扣除）
    assert single_strength > batch_strength, (
        f"Interference not applied: single={single_strength}, batch={batch_strength}"
    )
