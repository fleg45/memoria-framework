from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def _now() -> datetime:
    """返回当前 UTC 时间（带时区信息），作为时间戳字段的默认工厂函数。"""
    return datetime.now(timezone.utc)


@dataclass
class MemoryRecord:
    """Memoria 记忆系统的通用数据载体。

    每条记忆——无论层次、类型或生命周期阶段——都用此 dataclass 表示。
    三维分类体系 (Layer × Type × Lifecycle) 决定记忆的存储位置、语义含义和演化方式。
    """

    # ── Identity ──
    memory_id: str = field(default_factory=lambda: str(uuid4()))

    # ── 3-axis classification ──
    layer: str = "working"  # sensory | working | short_term | long_term | archive
    types: list[str] = field(default_factory=list)  # episodic, semantic, relational, ...
    type_weights: dict[str, float] = field(default_factory=dict)  # per-type strength, default 1.0
    lifecycle: str = "recorded"  # recorded | activated | decayed | consolidated | forgotten | archived | purged

    # ── Content ──
    content: Any = None
    content_hash: str = ""
    content_size_bytes: int = 0
    summary: str | None = None

    # ── Strength & importance ──
    importance: float = 0.5  # 0.0 - 1.0, initial importance at write time
    strength: float = 0.5  # 0.0 - 1.0, current strength (decays over time)
    half_life_hours: float = 168.0  # default 7 days
    attention_weight: float = 0.5  # 0.0 - 1.0, only used in L0/L1
    affective_valence: float | None = None  # -1.0 to 1.0, emotional valence
    affective_arousal: float | None = None  # 0.0 to 1.0, emotional arousal intensity

    # ── Timestamps ──
    event_time: datetime | None = None
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)
    last_accessed_at: datetime | None = None
    access_count: int = 0
    decayed_at: datetime | None = None

    # ── Ownership & source ──
    session_id: str = ""
    owner_id: str = ""
    source: str = "user_input"  # user_input | agent_reasoning | tool_output | system | external
    tags: list[str] = field(default_factory=list)

    # ── Context ──
    context: dict = field(default_factory=dict)

    # ── Relationships ──
    related_memories: list[str] = field(default_factory=list)
    consolidated_from: list[str] = field(default_factory=list)
    consolidated_to: str | None = None

    # ── Embedding ──
    embedding: list[float] | None = None
    embedding_model: str | None = None

    # ── Metadata ──
    metadata: dict = field(default_factory=dict)
    version: int = 1

    def to_dict(self) -> dict:
        """将本记录序列化为普通 dict（datetime → ISO 字符串）。"""
        from memoria.utils.serialization import serialize_record

        return serialize_record(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryRecord":
        """从 dict 反序列化为 MemoryRecord（ISO 字符串 → datetime）。

        Args:
            data: 由 to_dict() 产出的 dict。

        Returns:
            新建的 MemoryRecord 实例。
        """
        from memoria.utils.serialization import deserialize_record

        return deserialize_record(data, cls)
