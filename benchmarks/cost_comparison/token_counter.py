"""Token consumption estimator for Memoria operations.

Uses tiktoken if available, otherwise falls back to char/4 heuristic.
"""

from __future__ import annotations

import json


def estimate_tokens(text: str) -> int:
    """Estimate token count for a string.

    Uses tiktoken with cl100k_base encoding if available (OpenAI-compatible).
    Falls back to char/4 heuristic for Chinese/English mixed text.
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        pass

    # Simple heuristic: ~4 chars per token for English, ~2 for Chinese
    chinese_chars = sum(1 for c in text if "一" <= c <= "鿿")
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 2 + other_chars / 4)


class MemoriaCostEstimator:
    """Estimate Memoria token costs for various operational modes."""

    @staticmethod
    def store_no_llm(content: str) -> int:
        """Zero-LLM mode: no API calls, 0 tokens."""
        return 0

    @staticmethod
    def store_with_classify(content: str) -> int:
        """Auto-classify mode: prompt + content → ~200 tokens for classification."""
        classify_prompt = (
            "Classify the following content into one or more memory types: "
            "episodic, semantic, procedural, relational, affective, spatial, social, meta.\n\n"
            f"Content: {content}\n\n"
            "Return JSON: {\"types\": [...]}"
        )
        return estimate_tokens(classify_prompt) + 100  # output tokens

    @staticmethod
    def store_with_consolidation(contents: list[str]) -> int:
        """Consolidation: summarize N records → summary."""
        combined = "\n".join(f"- {c}" for c in contents)
        prompt = (
            "Summarize the following memory records into a concise long-term memory.\n\n"
            f"{combined}\n\n"
            "Return JSON: {\"summary\": \"...\", \"key_facts\": [...]}"
        )
        return estimate_tokens(prompt) + 200

    @staticmethod
    def recall_no_llm(query: str) -> int:
        """Keyword-only recall: 0 tokens."""
        return 0

    @staticmethod
    def recall_with_embedding(query: str) -> int:
        """Embedding-based recall: query → embedding vector."""
        return estimate_tokens(query)  # embedding API charges by input tokens

    @staticmethod
    def contextual_recall(query: str, memory_count: int = 10) -> int:
        """Full contextual recall with 5-pipeline processing."""
        # User query embedding + potential LLM emotion analysis
        return estimate_tokens(query) + 200


class Mem0CostEstimator:
    """Estimated Mem0 token costs based on public documentation.

    Mem0 uses LLM for every operation:
    - Store: LLM extracts facts → embeddings → vector DB
    - Recall: LLM analyzes query → embeddings → LLM rerank
    """

    @staticmethod
    def store(content: str) -> int:
        """Mem0 store: fact extraction + embedding."""
        extraction_prompt = (
            "Extract key facts and preferences from the following. "
            f"Content: {content}"
        )
        return estimate_tokens(extraction_prompt) + 500  # fact extraction + embedding

    @staticmethod
    def recall(query: str, result_count: int = 10) -> int:
        """Mem0 recall: query analysis + embedding + LLM reranking."""
        prompt = (
            "Given the user query, find relevant memories.\n"
            f"Query: {query}\n\n"
            "Return the most relevant memories."
        )
        return estimate_tokens(prompt) + result_count * 200  # rerank tokens


def benchmark_operation_costs(num_operations: int = 500) -> dict:
    """Estimate total token costs for a LongMemEval-S-sized benchmark.

    Args:
        num_operations: Number of store + recall pairs (LongMemEval-S = 500)

    Returns:
        Dict with cost comparisons
    """
    avg_content_len = 120
    avg_query_len = 25

    sample_content = "用户" + "讨论" * (avg_content_len // 4)
    sample_query = "查询" * (avg_query_len // 2)

    # Memoria — No LLM mode
    memoria_zero = {
        "store_tokens": 0,
        "recall_tokens": 0,
        "total_tokens": 0,
        "cost_per_1k": "$0.0000",
    }

    # Memoria — With LLM (auto_classify + occasional consolidation)
    classify_tokens = num_operations * MemoriaCostEstimator.store_with_classify(
        sample_content
    )
    consolidation_tokens = (num_operations // 10) * MemoriaCostEstimator.store_with_consolidation(
        [sample_content] * 3
    )
    embedding_recall_tokens = num_operations * MemoriaCostEstimator.recall_with_embedding(
        sample_query
    )
    memoria_llm = {
        "store_tokens": classify_tokens + consolidation_tokens,
        "recall_tokens": embedding_recall_tokens,
        "total_tokens": classify_tokens + consolidation_tokens + embedding_recall_tokens,
        "cost_per_1k": f"${(classify_tokens + consolidation_tokens + embedding_recall_tokens) / 1_000_000 * 0.14:.4f}",
    }

    # Mem0 estimated
    mem0_store = num_operations * Mem0CostEstimator.store(sample_content)
    mem0_recall = num_operations * Mem0CostEstimator.recall(sample_query)
    mem0 = {
        "store_tokens": mem0_store,
        "recall_tokens": mem0_recall,
        "total_tokens": mem0_store + mem0_recall,
        "cost_per_1k": f"${(mem0_store + mem0_recall) / 1_000_000 * 0.14:.4f}",
    }

    return {
        "num_operations": num_operations,
        "memoria_zero_llm": memoria_zero,
        "memoria_with_llm": memoria_llm,
        "mem0_estimated": mem0,
        "memoria_vs_mem0_ratio": (
            0.0
            if mem0["total_tokens"] == 0
            else round(memoria_llm["total_tokens"] / mem0["total_tokens"] * 100, 1)
        ),
    }


if __name__ == "__main__":
    result = benchmark_operation_costs(500)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nMemoria (zero LLM) vs Mem0: 0% token cost ({result['memoria_zero_llm']['total_tokens']:,} vs {result['mem0_estimated']['total_tokens']:,})")
    print(f"Memoria (with LLM) vs Mem0: {result['memoria_vs_mem0_ratio']}% token cost")
