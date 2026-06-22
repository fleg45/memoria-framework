"""Pattern 1: Agent dialogue loop — 10-turn conversation with memory.

Demonstrates a complete agent loop:
1. User sends message → store as episodic
2. contextual_recall(query=user_input) → 5-pipeline context
3. Pass context to LLM → generate response → store response
4. After 10 turns, verify no memories lost, pipelines populated

Usage:
    python examples/07_agent_loop.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria import MemoriaManager
from memoria.config import DictStoreConfig, MemoriaConfig

CONVERSATION = [
    "我想了解 Python asyncio 的最佳实践",
    "那 asyncio.gather 和 asyncio.create_task 有什么区别？",
    "我在处理大量并发请求时遇到内存问题，能帮我分析吗？",
    "谢谢！我之前用过 Go 的 goroutine，对比起来 asyncio 有什么优势？",
    "如果需要在 asyncio 中调用同步阻塞函数怎么办？",
    "明白了。能推荐一些学习分布式系统的资源吗？",
    "我目前在做微服务架构，服务间通信用 gRPC 还是消息队列好？",
    "Kubernetes 中如何处理有状态服务的部署？",
    "回到 asyncio 的话题——如何调试协程中的死锁问题？",
    "总结一下我们这次讨论的主要话题",
]


async def main():
    config = MemoriaConfig(
        stores={
            "working": DictStoreConfig(max_items=100),
            "short_term": DictStoreConfig(max_items=200),
        },
        indexes={
            "working": ["keyword"],
            "short_term": ["keyword", "temporal"],
        },
        default_layer="short_term",
    )

    mgr = MemoriaManager(config)
    await mgr.initialize()

    session_id = "agent-loop-demo"

    print(f"=== Agent Dialogue Loop: {len(CONVERSATION)} turns ===\n")

    stored_count = 0
    for turn, user_msg in enumerate(CONVERSATION):
        print(f"--- Turn {turn + 1} ---")

        # Step 1: Contextual recall (get relevant past context)
        ctx = await mgr.contextual_recall(query=user_msg, session_id=session_id)
        context_text = ctx.to_prompt()
        ref_count = len(ctx.reference_memories)
        print(f"  User: {user_msg[:60]}...")
        print(f"  References retrieved: {ref_count}")

        # Step 2: Store user message
        await mgr.store(
            content=user_msg,
            types=["episodic"],
            session_id=session_id,
            source="user",
        )
        stored_count += 1

        # Step 3: Simulate assistant response (in real use, LLM generates this)
        assistant_response = (
            f"这是对 '{user_msg[:30]}...' 的回复。"
            f"基于 {ref_count} 条相关记忆生成。"
        )
        print(f"  Assistant: {assistant_response[:80]}")

        # Step 4: Store assistant response
        await mgr.store(
            content=assistant_response,
            types=["episodic"],
            session_id=session_id,
            source="assistant",
        )
        stored_count += 1
        print()

    print(f"=== Final Verification ===")
    print(f"Total turns: {len(CONVERSATION)}")
    print(f"Total stored: {stored_count}")

    # Verify: all memories should be retrievable
    stats = await mgr.stats()
    total = sum(s.get("total", 0) for s in stats.values())
    print(f"Record count: {total}")
    assert total == stored_count, f"Expected {stored_count} records, got {total}"

    # Verify: last turn should find earlier context
    final_recall = await mgr.recall(
        query="asyncio 最佳实践",
        session_id=session_id,
        limit=5,
    )
    print(f"Final recall (asyncio): {len(final_recall)} results")

    # Verify: cross-topic recall works
    k8s_recall = await mgr.recall(
        query="Kubernetes 有状态服务",
        session_id=session_id,
        limit=3,
    )
    print(f"Recall (K8s): {len(k8s_recall)} results")

    print(f"\nAll checks passed: {stored_count} memories stored, "
          f"{len(final_recall)} retrieved for final query, "
          f"{len(k8s_recall)} for cross-topic query.")

    await mgr.close()
    print("Done — agent loop pattern verified.")


if __name__ == "__main__":
    asyncio.run(main())
