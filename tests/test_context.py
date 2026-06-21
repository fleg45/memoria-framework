import pytest
from memoria.context import (
    Constraint,
    EmotionalState,
    MemoryContext,
    Skill,
    UserProfile,
)
from memoria.record import MemoryRecord


def test_user_profile_defaults():
    up = UserProfile()
    assert up.traits == {}
    assert up.preferences == []
    assert up.expertise == []
    assert up.interaction_count == 0


def test_user_profile_custom():
    up = UserProfile(
        traits={"patience": 5, "expert": 3},
        preferences=["short answers", "python"],
        expertise=["backend", "ml"],
        interaction_count=42,
    )
    assert up.traits == {"patience": 5, "expert": 3}
    assert "short answers" in up.preferences
    assert "backend" in up.expertise
    assert up.interaction_count == 42


def test_skill_defaults():
    s = Skill()
    assert s.name == ""
    assert s.confidence == 0.0
    assert s.steps == []


def test_skill_custom():
    s = Skill(
        name="deploy",
        condition="deploy to production",
        steps=["build", "test", "deploy"],
        confidence=0.9,
        source_memory_id="mem-123",
    )
    assert s.name == "deploy"
    assert s.steps == ["build", "test", "deploy"]
    assert s.confidence == 0.9


def test_emotional_state_defaults():
    es = EmotionalState()
    assert es.valence == 0.0
    assert es.arousal == 0.0
    assert es.trend == "stable"
    assert es.dominant_emotion == "neutral"
    assert es.sample_count == 0


def test_emotional_state_custom():
    es = EmotionalState(
        valence=0.7,
        arousal=0.8,
        trend="rising",
        dominant_emotion="excited",
        sample_count=10,
    )
    assert es.valence == 0.7
    assert es.trend == "rising"
    assert es.dominant_emotion == "excited"


def test_constraint_defaults():
    c = Constraint()
    assert c.prohibitions == []
    assert c.avoidances == []
    assert c.permissions == []
    assert c.notifications == []


def test_constraint_custom():
    c = Constraint(
        prohibitions=["no external APIs"],
        avoidances=["eval()"],
        permissions=["read files"],
        notifications=["on deploy"],
    )
    assert len(c.prohibitions) == 1
    assert len(c.permissions) == 1


def test_memory_context_defaults():
    mc = MemoryContext(query="test query")
    assert mc.query == "test query"
    assert mc.reference_memories == []
    assert isinstance(mc.user_profile, UserProfile)
    assert isinstance(mc.skills, list)
    assert isinstance(mc.emotional_state, EmotionalState)
    assert isinstance(mc.constraints, Constraint)


def test_memory_context_to_prompt_empty():
    mc = MemoryContext(query="empty")
    prompt = mc.to_prompt()
    assert prompt == ""


def test_memory_context_to_prompt_with_references():
    r = MemoryRecord(content="Python guide", types=["semantic"])
    mc = MemoryContext(
        query="Python",
        reference_memories=[r],
    )
    prompt = mc.to_prompt()
    assert "参考信息" in prompt
    assert "Python guide" in prompt


def test_memory_context_to_prompt_with_profile():
    up = UserProfile(
        traits={"expert": 5},
        preferences=["Python"],
        expertise=["ML"],
    )
    mc = MemoryContext(query="test", user_profile=up)
    prompt = mc.to_prompt()
    assert "用户画像" in prompt
    assert "expert" in prompt


def test_memory_context_to_prompt_with_skills():
    s = Skill(name="code_review", steps=["check", "test"], confidence=0.8)
    mc = MemoryContext(query="review", skills=[s])
    prompt = mc.to_prompt()
    assert "可用技能" in prompt
    assert "code_review" in prompt


def test_memory_context_to_prompt_with_emotion():
    es = EmotionalState(dominant_emotion="happy", valence=0.6, arousal=0.4,
                        trend="stable", sample_count=5)
    mc = MemoryContext(query="test", emotional_state=es)
    prompt = mc.to_prompt()
    assert "情绪状态" in prompt
    assert "happy" in prompt


def test_memory_context_to_prompt_with_constraints():
    c = Constraint(prohibitions=["no eval"], permissions=["read"])
    mc = MemoryContext(query="test", constraints=c)
    prompt = mc.to_prompt()
    assert "行为约束" in prompt
    assert "no eval" in prompt


def test_memory_context_to_prompt_full():
    """Full prompt with all sections should have separators."""
    r = MemoryRecord(content="ref content")
    up = UserProfile(traits={"t1": 1})
    s = Skill(name="s1", confidence=0.5)
    es = EmotionalState(dominant_emotion="neutral", sample_count=3)
    c = Constraint(prohibitions=["no x"])

    mc = MemoryContext(
        query="full",
        reference_memories=[r],
        user_profile=up,
        skills=[s],
        emotional_state=es,
        constraints=c,
    )
    prompt = mc.to_prompt()
    assert "参考信息" in prompt
    assert "用户画像" in prompt
    assert "可用技能" in prompt
    assert "情绪状态" in prompt
    assert "行为约束" in prompt
    assert "\n\n" in prompt  # Double newline between sections
