import json
from datetime import datetime, timezone

from memoria.config import ConsolidationPolicyConfig
from memoria.llm.base import AbstractLLMProvider
from memoria.policy.base import AbstractMemoryPolicy
from memoria.record import MemoryRecord


class ConsolidationPolicy(AbstractMemoryPolicy):
    """整合策略：将分散的短期记忆合并为结构化的长期记忆。

    evaluate() 为单条记录无操作（整合是批量行为）。
    evaluate_batch() 将 L2 记忆按维度分组、生成摘要、写入 L3、标记原记忆。
    """

    def __init__(self, config: ConsolidationPolicyConfig | None = None,
                 l3_store=None, llm_provider: AbstractLLMProvider | None = None):
        self.config = config or ConsolidationPolicyConfig()
        self._l3_store = l3_store
        self._llm_provider = llm_provider

    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        return record  # No-op for single record

    async def evaluate_batch(self, records: list[MemoryRecord]) -> list[MemoryRecord]:
        if not records or self._l3_store is None:
            return records

        now = datetime.now(timezone.utc)
        delay_hours = self.config.consolidation_delay_hours

        candidates = [
            r for r in records
            if r.lifecycle in ("recorded", "activated", "decayed")
            and r.importance >= self.config.importance_threshold
            and (now - r.created_at).total_seconds() / 3600 >= delay_hours
        ]
        if not candidates:
            return records

        groups = {}
        for r in candidates:
            key = tuple(getattr(r, dim, "") for dim in self.config.group_by)
            groups.setdefault(key, []).append(r)

        for group_records in groups.values():
            if len(group_records) < 2:
                continue
            group_records.sort(key=lambda r: r.importance, reverse=True)
            batch = group_records[:self.config.max_group_size]

            if self.config.use_llm_for_summary and self._llm_provider is not None:
                summary = await self._llm_summary(batch)
            else:
                summary = self._simple_summary(batch)

            consolidated = MemoryRecord(
                layer="long_term",
                types=self._merge_types(batch),
                content=summary,
                summary=summary,
                importance=max(r.importance for r in batch) * 1.1,
                strength=max(r.importance for r in batch),
                consolidated_from=[r.memory_id for r in batch],
                session_id=batch[0].session_id,
                owner_id=batch[0].owner_id,
                source="consolidation",
                lifecycle="recorded",
            )
            consolidated.content_hash = ""
            consolidated.content_size_bytes = len(json.dumps(summary).encode("utf-8"))

            mid = await self._l3_store.insert(consolidated)

            for r in batch:
                r.lifecycle = "consolidated"
                r.consolidated_to = mid
                r.updated_at = now

        return records

    def _simple_summary(self, records: list[MemoryRecord]) -> str:
        top = sorted(records, key=lambda r: r.importance, reverse=True)[:3]
        parts = []
        for r in top:
            content = str(r.content) if r.content else ""
            if len(content) > 200:
                content = content[:200] + "..."
            parts.append(content)
        return " | ".join(parts)

    async def _llm_summary(self, records: list[MemoryRecord]) -> str:
        lines = []
        for i, r in enumerate(records, 1):
            content = str(r.content)[:500]
            lines.append(f"{i}. {content}")

        prompt = f"""你是一个记忆整合助手。以下是同一会话/实体下的多条短期记忆，
请将它们合并为一条简洁的长期记忆摘要，并提取不超过 5 条关键事实。

短期记忆列表：
{chr(10).join(lines)}

请返回 JSON：
{{"summary": "整合后的摘要（100字以内）", "key_facts": ["事实1", "事实2", ...]}}"""

        result = await self._llm_provider.generate_json(prompt)
        return result.get("summary", self._simple_summary(records))

    @staticmethod
    def _merge_types(records: list[MemoryRecord]) -> list[str]:
        types_set = set()
        for r in records:
            for t in r.types:
                types_set.add(t)
        return list(types_set)
