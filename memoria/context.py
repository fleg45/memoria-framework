from dataclasses import dataclass, field
from typing import Any


@dataclass
class UserProfile:
    """从社交记忆聚合的用户画像。"""

    traits: dict[str, Any] = field(default_factory=dict)
    preferences: list[str] = field(default_factory=list)
    expertise: list[str] = field(default_factory=list)
    interaction_count: int = 0
    last_updated: str = ""


@dataclass
class Skill:
    """从程序性记忆激活的技能。"""

    name: str = ""
    condition: str = ""
    steps: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source_memory_id: str = ""


@dataclass
class EmotionalState:
    """从情绪记忆推断的情绪状态。"""

    valence: float = 0.0
    arousal: float = 0.0
    trend: str = "stable"  # rising, falling, stable
    dominant_emotion: str = "neutral"
    sample_count: int = 0


@dataclass
class Constraint:
    """从元记忆和关系记忆中提取的约束条件。"""

    prohibitions: list[str] = field(default_factory=list)
    avoidances: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    notifications: list[str] = field(default_factory=list)


@dataclass
class MemoryContext:
    """contextual_recall() 的五管线聚合输出。"""

    query: str = ""
    reference_memories: list = field(default_factory=list)
    user_profile: UserProfile = field(default_factory=UserProfile)
    skills: list[Skill] = field(default_factory=list)
    emotional_state: EmotionalState = field(default_factory=EmotionalState)
    constraints: Constraint = field(default_factory=Constraint)
    related_records: list = field(default_factory=list)

    def to_prompt(self) -> str:
        """将所有管线输出拼接为可用于 LLM prompt 的文本。"""
        parts = []

        if self.reference_memories:
            ref_texts = []
            for r in self.reference_memories[:5]:
                content = str(r.content) if hasattr(r, "content") else str(r)
                ref_texts.append(f"- {content}")
            parts.append(f"[参考信息]\n{chr(10).join(ref_texts)}")

        up = self.user_profile
        if up.traits or up.preferences or up.expertise:
            profile_parts = []
            if up.traits:
                profile_parts.append(f"特征: {up.traits}")
            if up.preferences:
                profile_parts.append(f"偏好: {', '.join(up.preferences)}")
            if up.expertise:
                profile_parts.append(f"专长: {', '.join(up.expertise)}")
            parts.append(f"[用户画像]\n{chr(10).join(profile_parts)}")

        if self.skills:
            skill_texts = []
            for s in self.skills:
                steps_str = " → ".join(s.steps) if s.steps else "无步骤"
                skill_texts.append(f"- {s.name}: {steps_str} (置信度: {s.confidence:.2f})")
            parts.append(f"[可用技能]\n{chr(10).join(skill_texts)}")

        es = self.emotional_state
        if es.sample_count > 0:
            parts.append(
                f"[情绪状态]\n主导情绪: {es.dominant_emotion}, 趋势: {es.trend}, "
                f"效价: {es.valence:.2f}, 唤醒度: {es.arousal:.2f}"
            )

        c = self.constraints
        c_parts = []
        if c.prohibitions:
            c_parts.append(f"禁止: {', '.join(c.prohibitions)}")
        if c.avoidances:
            c_parts.append(f"避免: {', '.join(c.avoidances)}")
        if c.permissions:
            c_parts.append(f"允许: {', '.join(c.permissions)}")
        if c.notifications:
            c_parts.append(f"通知: {', '.join(c.notifications)}")
        if c_parts:
            parts.append(f"[行为约束]\n{chr(10).join(c_parts)}")

        return "\n\n".join(parts)
