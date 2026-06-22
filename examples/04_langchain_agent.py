"""Example: LangChain agent with Memoria memory adapter.

Demonstrates:
- Creating a MemoriaMemory adapter
- Multi-turn conversation with store/recall
- Memory persistence across turns
- Context retrieval using contextual_recall()

Usage:
    python examples/04_langchain_agent.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria import MemoriaManager
from memoria.config import DictStoreConfig, MemoriaConfig
from memoria.integrations.langchain import MemoriaMemory


async def main():
    config = MemoriaConfig(
        stores={
            "working": DictStoreConfig(max_items=200),
            "short_term": DictStoreConfig(max_items=200),
        },
        indexes={
            "working": ["keyword"],
            "short_term": ["keyword"],
        },
        default_layer="short_term",
    )

    mgr = MemoriaManager(config)
    await mgr.initialize()

    memory = MemoriaMemory(manager=mgr, session_id="demo-chat-001")

    # Simulate 5-turn conversation
    conversation = [
        ("I enjoy hiking in the mountains on weekends.", "That sounds wonderful! What trails do you like?"),
        ("I usually go to the Blue Ridge trail near my house.", "Blue Ridge is beautiful. How long have you been hiking?"),
        ("About 5 years now. I started after college.", "Five years is impressive! Do you hike alone or with friends?"),
        ("Usually with my dog Max. He's a golden retriever.", "Golden retrievers are great hiking companions!"),
        ("What was the name of my dog again?", None),  # Test memory retrieval
    ]

    for i, (user_msg, assistant_msg) in enumerate(conversation):
        print(f"\n=== Turn {i + 1} ===")

        # Load relevant context before responding
        context = memory.load_memory_variables({"input": user_msg})
        chat = context.get("chat_history", "")
        relevant = context.get("relevant_context", "")

        if chat:
            print(f"Chat history:\n{chat[:300]}...")
        if relevant:
            print(f"Relevant context:\n{relevant[:300]}...")

        print(f"User: {user_msg}")

        response = assistant_msg or "Your dog's name is Max, the golden retriever!"
        print(f"Assistant: {response}")

        # Save the turn
        memory.save_context({"input": user_msg}, {"output": response})

    # Check final stats
    stats = await mgr.stats()
    total = sum(s.get("total", 0) for s in stats.values())
    print(f"\n=== Final Stats ===")
    print(f"Total stored memories: {total}")
    print(f"Stats: {stats}")

    await mgr.close()
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
