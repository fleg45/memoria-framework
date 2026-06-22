"""Pattern 2: Cross-session knowledge accumulation.

Demonstrates that memories stored in one session are retrievable
in another session by the same owner (user identity).

Flow:
1. Session A: Store user preferences and facts
2. Session B (new session_id, same owner_id): Recall facts from Session A

Usage:
    python examples/06_cross_session.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria import MemoriaManager
from memoria.config import DictStoreConfig, MemoriaConfig


async def main():
    config = MemoriaConfig(
        stores={"short_term": DictStoreConfig(max_items=200)},
        indexes={"short_term": ["keyword"]},
        default_layer="short_term",
    )

    mgr = MemoriaManager(config)
    await mgr.initialize()

    owner_id = "user-42"
    facts = [
        ("我的名字是张三，是一名后端工程师", ["social"]),
        ("我主要使用 Python 和 Go 两种编程语言", ["semantic"]),
        ("我每天上午 9 点到公司，先处理 Code Review", ["episodic"]),
        ("我对 Kubernetes 和分布式系统特别感兴趣", ["semantic"]),
        ("我不喜欢在周五下午部署新版本", ["meta"]),
    ]

    # Session A: Store facts
    print("=== Session A: Storing user facts ===")
    session_a_id = "session-alpha-001"
    for content, types in facts:
        mid = await mgr.store(
            content=content,
            types=types,
            session_id=session_a_id,
            owner_id=owner_id,
        )
        print(f"  Stored: {mid[:8]}... — '{content[:40]}...'")

    # Session B: Cross-session recall
    print("\n=== Session B: Cross-session recall (different session_id) ===")
    session_b_id = "session-beta-002"

    queries = [
        ("用户是谁？", "social"),
        ("用户用什么编程语言？", "semantic"),
        ("用户的工作习惯是怎样的？", "episodic"),
        ("用户对什么技术感兴趣？", "semantic"),
        ("用户的部署偏好是什么？", "meta"),
    ]

    found = 0
    for query, expected_type in queries:
        results = await mgr.recall(
            query=query,
            owner_id=owner_id,
            limit=5,
        )
        matched = any(
            any(t == expected_type for t in r.types) for r in results
        )
        status = "OK" if results and matched else "MISS"
        if matched:
            found += 1
        top_content = results[0].content[:50] if results else "(none)"
        print(f"  [{status}] '{query}' → '{top_content}...'")

    print(f"\n=== Results: {found}/{len(queries)} facts retrieved cross-session ===")
    assert found >= 3, f"Expected at least 3 cross-session matches, got {found}"

    await mgr.close()
    print("Done — cross-session knowledge verified.")


if __name__ == "__main__":
    asyncio.run(main())
