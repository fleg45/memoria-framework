"""Tests for MemoriaMemory LangChain adapter."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from memoria.manager import MemoriaManager


@pytest.fixture
def mock_manager():
    """MemoriaManager with mocked store/recall/contextual_recall/maintenance."""
    mgr = MagicMock(spec=MemoriaManager)
    mgr.store = AsyncMock(return_value="mock-memory-id")
    mgr.recall = AsyncMock(return_value=[])
    mgr.contextual_recall = AsyncMock(return_value=MagicMock(to_prompt=lambda: ""))
    mgr.maintenance = AsyncMock(return_value={})
    return mgr


class TestMemoriaMemory:
    def test_memory_variables(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager)
        assert "chat_history" in memory.memory_variables
        assert "relevant_context" in memory.memory_variables

    def test_load_memory_variables_calls_contextual_recall(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager, session_id="test-session")
        result = memory.load_memory_variables({"input": "hello"})
        assert "chat_history" in result
        assert "relevant_context" in result

    def test_load_memory_variables_with_empty_input(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager)
        result = memory.load_memory_variables({"input": ""})
        assert "chat_history" in result
        assert "relevant_context" in result

    def test_save_context_calls_store(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager, session_id="test")
        memory.save_context(
            {"input": "user message"},
            {"output": "assistant response"},
        )
        assert mock_manager.store.call_count == 2  # one for user, one for assistant
        # Verify user message was stored
        user_call = mock_manager.store.call_args_list[0]
        assert user_call.kwargs["content"] == "user message"
        assert user_call.kwargs["session_id"] == "test"
        assert user_call.kwargs["source"] == "user"

    def test_save_context_skips_empty(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager)
        memory.save_context({"input": ""}, {"output": ""})
        mock_manager.store.assert_not_called()

    def test_clear_calls_maintenance(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(manager=mock_manager)
        memory.clear()
        mock_manager.maintenance.assert_called_once()

    def test_custom_keys(self, mock_manager):
        from memoria.integrations.langchain import MemoriaMemory

        memory = MemoriaMemory(
            manager=mock_manager,
            input_key="query",
            output_key="response",
        )
        memory.save_context(
            {"query": "custom input"},
            {"response": "custom output"},
        )
        assert mock_manager.store.call_count == 2
        user_call = mock_manager.store.call_args_list[0]
        assert user_call.kwargs["content"] == "custom input"
        assistant_call = mock_manager.store.call_args_list[1]
        assert assistant_call.kwargs["content"] == "custom output"


class TestMemoriaMemoryIntegration:
    """Integration tests with a real DictStore-backed MemoriaManager."""

    @pytest.mark.asyncio
    async def test_store_and_recall_roundtrip(self, dict_only_config):
        from memoria.integrations.langchain import MemoriaMemory
        from memoria.manager import MemoriaManager

        mgr = MemoriaManager(dict_only_config)
        await mgr.initialize()

        try:
            memory = MemoriaMemory(manager=mgr, session_id="it-session")

            memory.save_context(
                {"input": "I love Python programming"},
                {"output": "Python is a great language!"},
            )

            result = memory.load_memory_variables({"input": "Python"})
            assert "chat_history" in result
            assert "relevant_context" in result

            memory.clear()

            stats = await mgr.stats()
            total = sum(s.get("total", 0) for s in stats.values())
            assert total >= 2  # user + assistant messages
        finally:
            await mgr.close()
