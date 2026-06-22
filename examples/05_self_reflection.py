"""Pattern 3: Self-reflection loop — analyze failures, generate constraints.

Flow:
1. Inject failure experiences as episodic memories
2. Recall failures → LLM analyzes patterns → store meta constraints
3. Verify contextual_recall() constraint pipeline is populated

Usage:
    python examples/05_self_reflection.py [--api-key=sk-xxx]
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria import MemoriaManager
from memoria.config import DictStoreConfig, LLMConfig, MemoriaConfig


FAILURE_SCENARIOS = [
    {
        "content": "生产环境 asyncio.gather 未捕获异常导致服务崩溃，影响用户300+",
        "types": ["episodic"],
        "tags": ["failure", "production", "asyncio"],
    },
    {
        "content": "数据库连接池耗尽：未设置 max_connections 导致新请求全部超时",
        "types": ["episodic"],
        "tags": ["failure", "database", "connection-pool"],
    },
    {
        "content": "CI/CD 流水线中跳过测试直接部署，导致严重 bug 进入生产环境",
        "types": ["episodic"],
        "tags": ["failure", "CI/CD", "testing"],
    },
]

REFLECTION_PROMPT = (
    "分析以下失败经验，找出共同模式和根本原因。"
    "为每条模式生成一条 avoidance 约束规则。\n\n"
    "失败记录：\n{records}\n\n"
    "请返回 JSON：{{"
    '"patterns": ["模式1", "模式2"], '
    '"avoidances": ["约束规则1", "约束规则2"], '
    '"suggestions": ["改进建议1"]'
    "}}"
)


async def main(api_key: str | None = None):
    # Setup: DictStore so no DB needed
    config = MemoriaConfig(
        stores={
            "short_term": DictStoreConfig(max_items=200),
            "long_term": DictStoreConfig(max_items=200),
        },
        indexes={
            "short_term": ["keyword"],
            "long_term": ["keyword"],
        },
        default_layer="short_term",
    )

    if api_key:
        config.llm = LLMConfig(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
        )

    mgr = MemoriaManager(config)
    await mgr.initialize()

    print("=== Phase 1: Inject failure experiences ===")
    for i, scenario in enumerate(FAILURE_SCENARIOS):
        mid = await mgr.store(**scenario)
        print(f"  [{i + 1}] Stored: {mid[:8]}... — {scenario['content'][:40]}...")

    print("\n=== Phase 2: Recall failures and analyze ===")
    results = await mgr.recall(query="失败 崩溃 事故", types=["episodic"], limit=5)
    print(f"  Retrieved {len(results)} failure memories")

    if api_key and results:
        records_text = "\n".join(f"- {r.content}" for r in results)
        prompt = REFLECTION_PROMPT.format(records=records_text)
        from memoria.llm.openai_compatible import OpenAICompatibleLLMProvider

        llm = OpenAICompatibleLLMProvider(config.llm)
        analysis = await llm.generate_json(prompt, max_tokens=2048)
        avoidances = analysis.get("avoidances", [])
        print(f"  Analysis: {len(analysis.get('patterns', []))} patterns, "
              f"{len(avoidances)} avoidances")

        # Store as meta constraints
        for rule in avoidances:
            await mgr.store(
                content=rule,
                types=["meta"],
                importance=0.9,
                context={"type": "avoidance"},
            )
        print(f"  Stored {len(avoidances)} meta constraints")
    else:
        # Simulated without LLM
        avoidances = [
            "所有 async 调用必须包裹 try-except 并记录到 Sentry",
            "数据库连接池必须配置 max_connections 上限",
            "禁止跳过测试步骤直接部署到生产环境",
        ]
        for rule in avoidances:
            await mgr.store(
                content=rule,
                types=["meta"],
                importance=0.9,
                context={"type": "avoidance"},
            )
        print(f"  Stored {len(avoidances)} meta constraints (simulated)")

    print("\n=== Phase 3: Verify constraint pipeline ===")
    ctx = await mgr.contextual_recall(query="部署流程安全检查")
    prompt_text = ctx.to_prompt()
    has_constraints = "约束" in prompt_text or "avoidance" in prompt_text.lower()
    print(f"  Context length: {len(prompt_text)} chars")
    print(f"  Constraints present: {has_constraints}")
    print(f"\n  Context preview:\n{prompt_text[:500]}...")

    await mgr.close()
    print("\nDone — self-reflection pipeline verified.")


if __name__ == "__main__":
    api_key_arg = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(main(api_key_arg))
