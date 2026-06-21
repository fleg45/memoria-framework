import math
import time
from datetime import datetime, timezone

from memoria.config import DecayPolicyConfig
from memoria.policy.base import AbstractMemoryPolicy
from memoria.record import MemoryRecord


class DecayPolicy(AbstractMemoryPolicy):
    """基于半衰期衰减 + 回忆奖励 + 干扰惩罚的记忆演化策略。

    核心公式：strength = importance × 2^(-age/half_life) + recall_bonus - interference_penalty
    strength 低于 forget_threshold 则标记为 forgotten，
    低于 importance × 0.5 则从 recorded 退化为 decayed。
    """

    def __init__(self, config: DecayPolicyConfig | None = None):
        """初始化衰减策略。

        Args:
            config: 衰减策略配置，为 None 则使用默认值。
        """
        self.config = config or DecayPolicyConfig()

    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        """评估单条记忆，不对同层其他记忆计算干扰惩罚。

        Args:
            record: 待评估的记忆记录。

        Returns:
            更新了 strength 和 lifecycle 的记忆记录。
        """
        return self._decay(record, interference_penalty=0.0)

    async def evaluate_batch(
        self,
        records: list[MemoryRecord],
    ) -> list[MemoryRecord]:
        """批量评估多条记忆，基于类型密度计算干扰惩罚。

        当同类型记忆数量超过干扰密度阈值时，
        超出部分每条记扣除 0.001 × excess 的强度。

        Args:
            records: 待评估的记忆记录列表。

        Returns:
            评估后的记忆记录列表，每条记忆的 strength 和 lifecycle 可能已被更新。
        """
        type_counts: dict[str, int] = {}
        for r in records:
            for t in r.types:
                type_counts[t] = type_counts.get(t, 0) + 1

        results = []
        for record in records:
            interference = 0.0
            if self.config.interference_enabled:
                for t in record.types:
                    density = type_counts.get(t, 0)
                    if density > self.config.interference_density_threshold:
                        excess = density - self.config.interference_density_threshold
                        interference += excess * 0.001
            results.append(self._decay(record, interference_penalty=interference))
        return results

    def _decay(self, record: MemoryRecord, interference_penalty: float) -> MemoryRecord:
        """执行单条记忆的衰减计算（核心逻辑）。

        1. 按半衰期公式计算基础强度：importance × 2^(-age/half_life)
        2. 叠加回忆奖励：min(access_count × recall_bonus, max_recall_bonus)
        3. 扣除干扰惩罚：同类型密度过高时降低强度
        4. 根据最终强度触发生命周期变迁

        Args:
            record: 待衰减的记忆记录。
            interference_penalty: 干扰惩罚值（批评估时由外部传入）。

        Returns:
            更新后的记忆记录。
        """
        if record.lifecycle in ("forgotten", "archived", "purged"):
            return record

        now = datetime.now(timezone.utc)
        age_hours = (now - record.created_at).total_seconds() / 3600.0

        if record.half_life_hours > 0:
            decay_factor = 2 ** (-age_hours / record.half_life_hours)
        else:
            decay_factor = 1.0

        base_strength = record.importance * decay_factor

        recall_bonus = min(
            record.access_count * self.config.recall_bonus_per_access,
            self.config.max_recall_bonus,
        )

        record.strength = min(base_strength + recall_bonus - interference_penalty, 1.0)
        record.strength = max(record.strength, 0.0)

        if record.strength < self.config.forget_threshold:
            if record.lifecycle not in ("forgotten", "archived", "purged"):
                record.lifecycle = "forgotten"
                record.decayed_at = now
        elif record.strength < record.importance * 0.5:
            if record.lifecycle == "recorded":
                record.lifecycle = "decayed"
                record.decayed_at = now

        record.updated_at = now
        return record
