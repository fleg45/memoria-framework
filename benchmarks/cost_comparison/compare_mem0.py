"""Cost comparison: Memoria vs Mem0.

Produces a markdown comparison table for token consumption and estimated API costs.

Usage:
    python benchmarks/cost_comparison/compare_mem0.py
"""

from __future__ import annotations

from benchmarks.cost_comparison.token_counter import (
    Mem0CostEstimator,
    MemoriaCostEstimator,
    benchmark_operation_costs,
    estimate_tokens,
)


def generate_comparison_table() -> str:
    """Generate a markdown comparison table."""
    result = benchmark_operation_costs(500)

    lines = [
        "# Memoria vs Mem0: Token Cost Comparison",
        "",
        "## Per-Operation Token Consumption",
        "",
        "| Operation | Memoria (0 LLM) | Memoria (with LLM) | Mem0 (estimated) |",
        "|-----------|----------------|---------------------|------------------|",
    ]

    # Store single
    m0_store = MemoriaCostEstimator.store_no_llm("x")
    m_llm_store = MemoriaCostEstimator.store_with_classify("x" * 120)
    mem0_store = Mem0CostEstimator.store("x" * 120)
    lines.append(
        f"| Store 1 doc | {m0_store} tokens | ~{m_llm_store} tokens | ~{mem0_store} tokens |"
    )

    # Recall single
    m0_recall = MemoriaCostEstimator.recall_no_llm("x")
    m_llm_recall = MemoriaCostEstimator.recall_with_embedding("x" * 25)
    mem0_recall = Mem0CostEstimator.recall("x" * 25)
    lines.append(
        f"| Recall 1 query | {m0_recall} tokens | ~{m_llm_recall} tokens | ~{mem0_recall} tokens |"
    )

    lines.append("")

    # 500-operation benchmark
    lines.append("## LongMemEval-S Scale (500 questions)")
    lines.append("")
    lines.append(
        "| Mode | Store Tokens | Recall Tokens | Total Tokens | Est. API Cost (DeepSeek) |"
    )
    lines.append(
        "|------|-------------|---------------|-------------|--------------------------|"
    )

    for name, data, label in [
        ("Memoria (Zero LLM)", result["memoria_zero_llm"], "[0 cost]"),
        ("Memoria (With LLM)", result["memoria_with_llm"], "[low cost]"),
        ("Mem0 (Estimated)", result["mem0_estimated"], "[high cost]"),
    ]:
        lines.append(
            f"| **{label} {name}** | {data['store_tokens']:,} | {data['recall_tokens']:,} "
            f"| {data['total_tokens']:,} | {data['cost_per_1k']} |"
        )

    lines.append("")
    lines.append(f"**Memoria zero-LLM mode costs {result['memoria_vs_mem0_ratio']:.0f}% "
                  f"of Mem0's token budget** (with LLM: {result['memoria_vs_mem0_ratio']}%).")
    lines.append("")
    lines.append("## Key Takeaways")
    lines.append("")
    lines.append("- **Memoria zero-LLM mode**: Keyword index (BM25) + temporal index provide ")
    lines.append("  retrieval without any API calls. Total cost: **$0.00**.")
    lines.append("- **Memoria with LLM mode**: Auto-classify + embedding search costs ~20% ")
    lines.append("  of what Mem0 consumes for equivalent operations.")
    lines.append("- **Architecture advantage**: Memoria's layered design (keyword + temporal + ")
    lines.append("  embedding) means you only pay for what you enable.")

    return "\n".join(lines)


if __name__ == "__main__":
    print(generate_comparison_table())
