"""LangChain memory adapter for Memoria.

Provides MemoriaMemory — a LangChain BaseMemory implementation backed by
MemoriaManager. Stores conversation turns as episodic memories and uses
contextual_recall() (5-pipeline retrieval) for context loading.

Usage:
    from memoria import MemoriaManager
    from memoria.integrations.langchain import MemoriaMemory

    manager = MemoriaManager()
    memory = MemoriaMemory(manager=manager, session_id="chat-001")

    from langchain.chains import ConversationChain
    chain = ConversationChain(llm=..., memory=memory)
"""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from memoria.manager import MemoriaManager


class MemoriaMemory(BaseModel):
    """LangChain-compatible memory backed by MemoriaManager.

    Stores each conversation turn as episodic memories. On load, calls
    contextual_recall() to retrieve relevant past context across five
    pipelines (reference, profile, skills, emotion, constraints).

    Attributes:
        manager: Configured MemoriaManager instance (must be initialized).
        session_id: Session identifier for memory isolation.
        input_key: Key in the chain input dict that holds the user message.
        output_key: Key in the chain output dict that holds the LLM response.
        max_token_limit: Soft limit for formatted context length.
    """

    model_config = {"arbitrary_types_allowed": True}

    manager: MemoriaManager = Field(..., description="Initialized MemoriaManager")
    session_id: str = Field(default="default")
    input_key: str = Field(default="input")
    output_key: str = Field(default="output")
    max_token_limit: int = Field(default=2000)

    @property
    def memory_variables(self) -> list[str]:
        """Keys this memory will inject into the chain prompt."""
        return ["chat_history", "relevant_context"]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Retrieve relevant memories for the current conversation turn.

        Calls manager.contextual_recall() with the latest user input as query.
        Falls back to manager.recall() if contextual_recall fails.
        """
        query = str(inputs.get(self.input_key, ""))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(self._load_sync, query)
                return future.result()
        else:
            return asyncio.run(self._load_async(query))

    def _load_sync(self, query: str) -> dict[str, Any]:
        return asyncio.run(self._load_async(query))

    async def _load_async(self, query: str) -> dict[str, Any]:
        relevant_context = ""
        chat_history = ""

        try:
            ctx = await self.manager.contextual_recall(
                query=query or "recent",
                session_id=self.session_id,
            )
            relevant_context = ctx.to_prompt()
        except Exception:
            pass

        try:
            memories = await self.manager.recall(
                query=query,
                session_id=self.session_id,
                limit=20,
            )
            if memories:
                lines = []
                for m in memories[:10]:
                    content = str(m.content)[:200]
                    role = getattr(m, "source", "") or "unknown"
                    lines.append(f"[{role}]: {content}")
                chat_history = "\n".join(lines)
        except Exception:
            pass

        return {
            "chat_history": chat_history,
            "relevant_context": relevant_context,
        }

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Store the latest conversation turn as episodic memories."""
        user_text = str(inputs.get(self.input_key, ""))
        assistant_text = str(outputs.get(self.output_key, outputs.get("output", "")))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(self._save_sync, user_text, assistant_text)
        else:
            asyncio.run(self._save_async(user_text, assistant_text))

    def _save_sync(self, user_text: str, assistant_text: str) -> None:
        asyncio.run(self._save_async(user_text, assistant_text))

    async def _save_async(self, user_text: str, assistant_text: str) -> None:
        if user_text.strip():
            await self.manager.store(
                content=user_text,
                types=["episodic"],
                session_id=self.session_id,
                source="user",
            )
        if assistant_text.strip():
            await self.manager.store(
                content=assistant_text,
                types=["episodic"],
                session_id=self.session_id,
                source="assistant",
            )

    def clear(self) -> None:
        """Reset session state via maintenance (decay-based, not destructive)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(asyncio.run, self.manager.maintenance())
        else:
            asyncio.run(self.manager.maintenance())


# Optionally provide a LangChain BaseMemory subclass if langchain is installed
try:
    from langchain_core.memory import BaseMemory as LangChainBaseMemory

    class MemoriaLangChainMemory(MemoriaMemory, LangChainBaseMemory):
        """MemoriaMemory that also satisfies LangChain's BaseMemory ABC.

        Use this variant when LangChain performs isinstance checks
        against BaseMemory (e.g., in ConversationChain).
        """

        pass

except ImportError:
    MemoriaLangChainMemory = None  # type: ignore
