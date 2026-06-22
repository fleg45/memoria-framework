"""Benchmark evaluation metrics: R@K, NDCG@K, MRR."""

import math


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int = 5) -> float:
    """R@K: fraction of relevant items found in top-K results.

    Args:
        relevant_ids: set of ground-truth relevant document IDs
        retrieved_ids: ranked list of retrieved document IDs
        k: cutoff rank
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(
    relevance_scores: dict[str, float],
    retrieved_ids: list[str],
    k: int = 5,
) -> float:
    """NDCG@K: Normalized Discounted Cumulative Gain.

    Args:
        relevance_scores: mapping of document ID to relevance score (binary or graded)
        retrieved_ids: ranked list of retrieved document IDs
        k: cutoff rank
    """
    if not relevance_scores:
        return 0.0

    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        rel = relevance_scores.get(rid, 0.0)
        if rel > 0 and i > 0:
            dcg += rel / math.log2(i + 1)
        elif rel > 0:
            dcg += rel

    ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        if i == 0:
            idcg += rel
        else:
            idcg += rel / math.log2(i + 1)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def mrr(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """MRR: Mean Reciprocal Rank — 1 / rank of first relevant hit.

    Args:
        relevant_ids: set of ground-truth relevant document IDs
        retrieved_ids: ranked list of retrieved document IDs
    """
    for i, rid in enumerate(retrieved_ids):
        if rid in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int = 5) -> float:
    """Precision@K: fraction of top-K results that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k
