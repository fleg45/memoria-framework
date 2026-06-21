import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from memoria.config import LLMConfig, ConsolidationPolicyConfig
from memoria.llm.base import AbstractLLMProvider
from memoria.llm.openai_compatible import OpenAICompatibleLLMProvider


# ── AbstractLLMProvider ──


def test_abstract_llm_provider_cannot_instantiate():
    """AbstractLLMProvider should require generate() and generate_json() to be implemented."""
    with pytest.raises(TypeError):
        AbstractLLMProvider()  # type: ignore


# ── OpenAICompatibleLLMProvider ──


def test_extract_json_valid():
    """Valid JSON should be parsed correctly."""
    text = 'blah blah {"summary": "hello", "key_facts": ["a", "b"]} more text'
    result = OpenAICompatibleLLMProvider._extract_json(text)
    assert result == {"summary": "hello", "key_facts": ["a", "b"]}


def test_extract_json_nested():
    """Nested JSON with braces should be parsed correctly."""
    text = 'prefix {"summary": "ok", "nested": {"a": 1}} suffix'
    result = OpenAICompatibleLLMProvider._extract_json(text)
    assert result == {"summary": "ok", "nested": {"a": 1}}


def test_extract_json_no_braces():
    """When no JSON is found, return raw text as summary."""
    text = "plain text with no json"
    result = OpenAICompatibleLLMProvider._extract_json(text)
    assert result == {"summary": text}


def test_extract_json_invalid_between_braces():
    """When the first {...} block is not valid JSON, fallback to summary."""
    text = '{"summary": bad unquoted value} trailing'
    result = OpenAICompatibleLLMProvider._extract_json(text)
    assert "summary" in result


def test_config_stores_fields():
    """LLMConfig should store all fields correctly."""
    cfg = LLMConfig(
        provider="openai_compatible",
        model="test-model",
        api_key="sk-test",
        base_url="http://localhost:8080/v1",
        temperature=0.7,
        max_tokens=2048,
    )
    assert cfg.model == "test-model"
    assert cfg.api_key == "sk-test"
    assert cfg.base_url == "http://localhost:8080/v1"
    assert cfg.temperature == 0.7
    assert cfg.max_tokens == 2048


def test_config_defaults():
    """Default LLMConfig should have model='' (must be set explicitly)."""
    cfg = LLMConfig()
    assert cfg.model == ""  # No vendor default
    assert cfg.provider == "openai_compatible"


# ── OpenAICompatibleLLMProvider __init__ ──


def test_llm_init_uses_config_api_key():
    """OpenAICompatibleLLMProvider should use api_key from config."""
    import sys
    mock_openai = MagicMock()
    sys.modules["openai"] = mock_openai
    try:
        provider = OpenAICompatibleLLMProvider(LLMConfig(
            model="test-model",
            api_key="sk-config-key",
        ))
    finally:
        sys.modules.pop("openai", None)

    assert provider._model == "test-model"
    assert provider._temperature == 0.3
    assert provider._max_tokens == 1024


def test_llm_init_falls_back_to_env_vars():
    """OpenAICompatibleLLMProvider should fall back to env vars."""
    import sys
    mock_openai = MagicMock()
    sys.modules["openai"] = mock_openai
    try:
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-env-key"}, clear=True):
            provider = OpenAICompatibleLLMProvider(LLMConfig(
                model="test-model",
            ))
    finally:
        sys.modules.pop("openai", None)

    assert provider._model == "test-model"


# ── OpenAICompatibleLLMProvider.generate / generate_json ──


@pytest.mark.asyncio
async def test_generate_calls_chat_completions():
    """generate() should call client.chat.completions.create with correct args."""
    import sys
    mock_openai = MagicMock()
    fake_client = MagicMock()
    fake_choice = MagicMock()
    fake_choice.message.content = "LLM response text"
    fake_resp = MagicMock()
    fake_resp.choices = [fake_choice]
    fake_client.chat.completions.create = AsyncMock(return_value=fake_resp)
    mock_openai.AsyncOpenAI.return_value = fake_client
    sys.modules["openai"] = mock_openai

    try:
        provider = OpenAICompatibleLLMProvider(LLMConfig(
            model="deepseek-chat",
            api_key="sk-test",
            temperature=0.5,
            max_tokens=500,
        ))
        result = await provider.generate("Hello world")
    finally:
        sys.modules.pop("openai", None)

    assert result == "LLM response text"
    fake_client.chat.completions.create.assert_called_once_with(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello world"}],
        temperature=0.5,
        max_tokens=500,
    )


@pytest.mark.asyncio
async def test_generate_respects_kwargs():
    """generate() should allow overriding temperature and max_tokens via kwargs."""
    import sys
    mock_openai = MagicMock()
    fake_client = MagicMock()
    fake_choice = MagicMock()
    fake_choice.message.content = "result"
    fake_resp = MagicMock()
    fake_resp.choices = [fake_choice]
    fake_client.chat.completions.create = AsyncMock(return_value=fake_resp)
    mock_openai.AsyncOpenAI.return_value = fake_client
    sys.modules["openai"] = mock_openai

    try:
        provider = OpenAICompatibleLLMProvider(LLMConfig(
            model="gpt-4o-mini",
            api_key="sk-test",
        ))
        await provider.generate("prompt", temperature=0.1, max_tokens=100)
    finally:
        sys.modules.pop("openai", None)

    call_kw = fake_client.chat.completions.create.call_args[1]
    assert call_kw["temperature"] == 0.1
    assert call_kw["max_tokens"] == 100


@pytest.mark.asyncio
async def test_generate_handles_none_content():
    """generate() should return '' when response content is None."""
    import sys
    mock_openai = MagicMock()
    fake_client = MagicMock()
    fake_choice = MagicMock()
    fake_choice.message.content = None
    fake_resp = MagicMock()
    fake_resp.choices = [fake_choice]
    fake_client.chat.completions.create = AsyncMock(return_value=fake_resp)
    mock_openai.AsyncOpenAI.return_value = fake_client
    sys.modules["openai"] = mock_openai

    try:
        provider = OpenAICompatibleLLMProvider(LLMConfig(
            model="test-model",
            api_key="sk-test",
        ))
        result = await provider.generate("prompt")
    finally:
        sys.modules.pop("openai", None)

    assert result == ""


@pytest.mark.asyncio
async def test_generate_json_appends_json_instruction():
    """generate_json() should append JSON output instruction to prompt."""
    import sys
    mock_openai = MagicMock()
    fake_client = MagicMock()
    fake_choice = MagicMock()
    fake_choice.message.content = '{"result": "ok"}'
    fake_resp = MagicMock()
    fake_resp.choices = [fake_choice]
    fake_client.chat.completions.create = AsyncMock(return_value=fake_resp)
    mock_openai.AsyncOpenAI.return_value = fake_client
    sys.modules["openai"] = mock_openai

    try:
        provider = OpenAICompatibleLLMProvider(LLMConfig(
            model="test-model",
            api_key="sk-test",
        ))
        result = await provider.generate_json("Classify this text")
    finally:
        sys.modules.pop("openai", None)

    assert result == {"result": "ok"}
    call_prompt = fake_client.chat.completions.create.call_args[1]["messages"][0]["content"]
    assert "Classify this text" in call_prompt
    assert "Return ONLY valid JSON" in call_prompt


# ── ConsolidationPolicy with LLM provider injection ──


@pytest.mark.asyncio
async def test_consolidation_with_mock_llm():
    """ConsolidationPolicy should delegate to llm_provider.generate_json()."""
    from memoria.policy.consolidation import ConsolidationPolicy
    from memoria.store.dict_store import DictStore
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    mock_llm = AsyncMock(spec=AbstractLLMProvider)
    mock_llm.generate_json.return_value = {
        "summary": "Mock 整合摘要",
        "key_facts": ["事实A", "事实B"],
    }

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.3,
        use_llm_for_summary=True,
    )
    l3_store = DictStore()
    await l3_store.initialize()
    l3_store.config.ttl_seconds = 0

    policy = ConsolidationPolicy(config, l3_store=l3_store, llm_provider=mock_llm)

    now = datetime.now(timezone.utc)
    r1 = MemoryRecord(
        content="Issue with login", layer="short_term",
        types=["episodic"], lifecycle="recorded", importance=0.5,
        session_id="s1", owner_id="u1", created_at=now,
    )
    r2 = MemoryRecord(
        content="Login fix deployed", layer="short_term",
        types=["episodic"], lifecycle="recorded", importance=0.6,
        session_id="s1", owner_id="u1", created_at=now,
    )

    await policy.evaluate_batch([r1, r2])

    mock_llm.generate_json.assert_called_once()
    l3_records = await l3_store.list_all(limit=10, offset=0)
    assert len(l3_records) == 1
    assert l3_records[0].summary == "Mock 整合摘要"
    await l3_store.close()


@pytest.mark.asyncio
async def test_consolidation_uses_simple_summary_when_no_llm():
    """When use_llm_for_summary=True but no llm_provider, fallback to _simple_summary."""
    from memoria.policy.consolidation import ConsolidationPolicy
    from memoria.store.dict_store import DictStore
    from memoria.record import MemoryRecord
    from datetime import datetime, timezone

    config = ConsolidationPolicyConfig(
        consolidation_delay_hours=0,
        importance_threshold=0.3,
        use_llm_for_summary=True,  # enabled but no provider
    )
    l3_store = DictStore()
    await l3_store.initialize()
    l3_store.config.ttl_seconds = 0

    # No llm_provider passed — should fall back to text concatenation
    policy = ConsolidationPolicy(config, l3_store=l3_store)

    now = datetime.now(timezone.utc)
    r1 = MemoryRecord(
        content="First memory", layer="short_term",
        types=["episodic"], lifecycle="recorded", importance=0.5,
        session_id="s1", created_at=now,
    )
    r2 = MemoryRecord(
        content="Second memory", layer="short_term",
        types=["episodic"], lifecycle="recorded", importance=0.6,
        session_id="s1", created_at=now,
    )

    await policy.evaluate_batch([r1, r2])

    l3_records = await l3_store.list_all(limit=10, offset=0)
    assert len(l3_records) == 1
    # Should contain content from both source records
    assert "Second memory" in l3_records[0].summary
    assert "First memory" in l3_records[0].summary
    await l3_store.close()
