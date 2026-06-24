"""Error diagnosis for LongMemEval-S — where do answers get lost?

Checks for each question:
1. Is the answer in the BM25 recall pool (top-N)? At what rank?
2. If LLM reranker is used, does the answer survive reranking?
3. Categorizes failures by loss stage and question type.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common.loader import create_benchmark_manager
from benchmarks.longmemeval_s.run import (
    _parse_date,
    _get_time_window,
    _llm_rerank,
    _expand_query,
    _entity_temporal_boost,
    _extract_key_terms,
    _find_relevant_ids,
)


async def diagnose(
    dataset_path: str,
    use_embedding: bool = False,
    use_rerank: bool = False,
    use_entity_boost: bool = True,
    api_key: str | None = None,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    embedding_api_key: str | None = None,
    embedding_api_base_url: str = "https://api.siliconflow.cn/v1",
    embedding_api_model: str = "BAAI/bge-large-en-v1.5",
    k: int = 5,
    limit: int | None = None,
    start_index: int = 0,
    max_chars_per_msg: int = 300,
) -> dict:
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        instances = data.get("instances", data.get("data", []))
    else:
        instances = data
    if start_index:
        instances = instances[start_index:]
    if limit:
        instances = instances[:limit]

    print(f"Diagnosing {len(instances)} instances...")

    # Stats
    stats = {
        "total": 0,
        "hit": 0,
        "miss": 0,
        # Where answers are lost
        "not_in_recall_pool": 0,        # Answer not in top-N BM25 results
        "in_pool_not_top_k": 0,          # In pool but rank > k (without rerank)
        "rerank_dropped": 0,             # In top-k before rerank, dropped after
        "rerank_promoted": 0,            # Not in top-k before rerank, promoted after
        "rerank_no_change": 0,           # Rerank didn't change top-k status
        # Per-type breakdown
        "by_type": defaultdict(lambda: {
            "total": 0, "hit": 0,
            "not_in_pool": 0, "in_pool_not_top_k": 0,
            "rerank_dropped": 0, "rerank_promoted": 0,
        }),
        # Rank distribution of answers in recall pool
        "answer_ranks": [],              # BM25 ranks of answers (when in pool)
        "answer_ranks_after_rerank": [], # Ranks after reranking
        # Recall pool stats
        "recall_pool_sizes": [],
    }

    recall_multiplier = 10 if use_rerank else 2

    for inst_idx, instance in enumerate(instances):
        manager = create_benchmark_manager(
            use_embedding=use_embedding,
            use_llm=False,
            api_key=api_key,
            api_base_url=api_base_url,
            api_model=api_model,
            embedding_api_key=embedding_api_key,
            embedding_api_base_url=embedding_api_base_url,
            embedding_api_model=embedding_api_model,
        )
        await manager.initialize()

        sessions = instance.get("sessions",
            instance.get("haystack_sessions",
            instance.get("S", instance.get("dialog", []))))
        session_ids = instance.get("session_ids",
            instance.get("haystack_session_ids", []))
        answer_session_ids = instance.get("answer_session_ids", [])
        haystack_dates = instance.get("haystack_dates", [])
        question_type = instance.get("question_type", "")
        question_date = instance.get("question_date", "")

        questions = instance.get("questions", [])
        if not questions and "question" in instance:
            questions = [{
                "question": instance["question"],
                "timestamp": instance.get("t_q", instance.get("question_timestamp")),
                "answer": instance.get("a", instance.get("answer", "")),
            }]

        if not sessions:
            await manager.close()
            continue

        time_window = _get_time_window(question_date, question_type, haystack_dates)

        # Store
        memory_id_map: dict[int, str] = {}
        turn_idx = 0
        for si, session in enumerate(sessions):
            session_id = session_ids[si] if si < len(session_ids) else f"inst{inst_idx}_s{si}"
            session_date_str = haystack_dates[si] if si < len(haystack_dates) else None
            event_time = _parse_date(session_date_str) if session_date_str else None
            if isinstance(session, list):
                messages = session
            elif isinstance(session, dict):
                messages = session.get("messages", session.get("turns", []))
            else:
                continue
            for msg in messages:
                content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
                if not content:
                    continue
                mid = await manager.store(
                    content=content,
                    types=["episodic"],
                    session_id=session_id,
                    source=msg.get("role", "user") if isinstance(msg, dict) else "user",
                    event_time=event_time,
                )
                memory_id_map[turn_idx] = mid
                turn_idx += 1

        # Batch embed
        if use_embedding and turn_idx > 0:
            for layer_name in ("short_term", "long_term"):
                store = manager._stores.get(layer_name)
                if store is None:
                    continue
                try:
                    all_recs = await store.list_all(limit=100000)
                    unembedded = [r for r in all_recs if r.embedding is None]
                    if unembedded:
                        texts = [str(r.content) for r in unembedded]
                        provider = getattr(manager, '_embedding_provider', None)
                        if provider:
                            vecs = await provider.embed(texts)
                            for rec, vec in zip(unembedded, vecs):
                                rec.embedding = vec
                                rec.embedding_model = (
                                    manager.config.embedding.model
                                    if manager.config.embedding else None
                                )
                                await store.update(rec)
                                for idx in manager._indexes.get(layer_name, []):
                                    from memoria.index.embedding_index import EmbeddingIndex
                                    if isinstance(idx, EmbeddingIndex):
                                        await idx.index(rec)
                except Exception:
                    pass

        for q in questions:
            question_text = q.get("question", q.get("q", ""))
            if not question_text:
                continue

            qtype = q.get("question_type", question_type or "unknown")
            relevant_ids = _find_relevant_ids(
                q, memory_id_map, sessions, session_ids, answer_session_ids
            )

            if not relevant_ids:
                continue  # Can't evaluate without ground truth

            recall_limit = k * recall_multiplier
            if qtype == "knowledge-update":
                recall_limit = max(recall_limit, k * 6)

            ref_time = None

            results = await manager.recall(
                query=question_text,
                limit=recall_limit,
                time_range=time_window,
            )

            stats["recall_pool_sizes"].append(len(results))

            # Find answer rank in BM25 results
            answer_rank = None
            for rank, r in enumerate(results):
                if r.memory_id in relevant_ids:
                    answer_rank = rank
                    break

            # Determine loss stage
            if answer_rank is not None:
                stats["answer_ranks"].append(answer_rank)
                if answer_rank < k:
                    # Answer is in top-k — it's a hit (before rerank)
                    pass
                else:
                    stats["in_pool_not_top_k"] += 1

            # Apply entity boost for KU
            if use_entity_boost and qtype == "knowledge-update":
                question_date_dt = _parse_date(question_date) if question_date else None
                results = _entity_temporal_boost(results, question_text, question_date_dt)
                # Re-check rank after boost
                for rank, r in enumerate(results):
                    if r.memory_id in relevant_ids:
                        answer_rank = rank
                        break

            # Apply LLM rerank
            if use_rerank and api_key:
                reranked = await _llm_rerank(
                    question_text, results, api_key, api_base_url, api_model,
                    question_type=qtype,
                    max_chars_per_msg=max_chars_per_msg,
                )
                reranked = reranked[:k * 2]

                # Find rank after rerank
                answer_rank_after = None
                for rank, r in enumerate(reranked):
                    if r.memory_id in relevant_ids:
                        answer_rank_after = rank
                        break

                if answer_rank is not None and answer_rank < k:
                    # Was in top-k before rerank
                    if answer_rank_after is not None and answer_rank_after < k:
                        stats["rerank_no_change"] += 1
                    else:
                        stats["rerank_dropped"] += 1
                elif answer_rank is not None and answer_rank >= k:
                    # Was not in top-k before rerank
                    if answer_rank_after is not None and answer_rank_after < k:
                        stats["rerank_promoted"] += 1

                final_rank = answer_rank_after
            else:
                final_rank = answer_rank

            # Record outcome
            stats["total"] += 1
            bt = stats["by_type"][qtype]
            bt["total"] += 1

            if final_rank is not None and final_rank < k:
                stats["hit"] += 1
                bt["hit"] += 1
            else:
                stats["miss"] += 1
                if answer_rank is None:
                    stats["not_in_recall_pool"] += 1
                    bt["not_in_pool"] += 1
                elif use_rerank and answer_rank < k:
                    bt["rerank_dropped"] += 1
                elif answer_rank >= k:
                    bt["in_pool_not_top_k"] += 1

        await manager.close()

        if (inst_idx + 1) % 50 == 0:
            print(f"  Processed {inst_idx + 1}/{len(instances)}...")

    # Print report
    print(f"\n{'='*60}")
    print(f"Error Diagnosis Report (k={k})")
    print(f"{'='*60}")
    print(f"Total questions: {stats['total']}")
    print(f"R@{k}: {stats['hit']/stats['total']:.4f}" if stats['total'] else "N/A")
    print(f"Misses: {stats['miss']}/{stats['total']}")

    print(f"\n--- Loss Stage Breakdown ---")
    print(f"  Answer NOT in recall pool:    {stats['not_in_recall_pool']:3d} ({stats['not_in_recall_pool']/stats['total']*100:.1f}%)" if stats['total'] else "")
    print(f"  Answer in pool, rank >= k:     {stats['in_pool_not_top_k']:3d} ({stats['in_pool_not_top_k']/stats['total']*100:.1f}%)" if stats['total'] else "")

    if use_rerank:
        print(f"\n--- LLM Rerank Impact ---")
        print(f"  Was top-k, stayed top-k:       {stats['rerank_no_change']}")
        print(f"  Was top-k, DROPPED by rerank:  {stats['rerank_dropped']}  ← BAD")
        print(f"  Was NOT top-k, PROMOTED:       {stats['rerank_promoted']}  ← GOOD")

    if stats["answer_ranks"]:
        import statistics
        print(f"\n--- BM25 Answer Rank Distribution ---")
        print(f"  Answers in recall pool: {len(stats['answer_ranks'])}/{stats['total']}")
        print(f"  Mean rank:  {statistics.mean(stats['answer_ranks']):.1f}")
        print(f"  Median rank: {statistics.median(stats['answer_ranks']):.1f}")
        print(f"  Min/Max:    {min(stats['answer_ranks'])}/{max(stats['answer_ranks'])}")
        # Rank buckets
        buckets = [(0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 9999)]
        for lo, hi in buckets:
            count = sum(1 for r in stats["answer_ranks"] if lo <= r < hi)
            label = f"rank [{lo}, {hi})" if hi < 9999 else f"rank >= {lo}"
            print(f"    {label:20s}: {count:3d} ({count/len(stats['answer_ranks'])*100:.1f}%)")

    # Per-type breakdown
    print(f"\n--- By Question Type ---")
    for qtype in sorted(stats["by_type"]):
        bt = stats["by_type"][qtype]
        t = bt["total"]
        r = bt["hit"] / t if t else 0
        not_in = bt["not_in_pool"] / t * 100 if t else 0
        not_top = bt["in_pool_not_top_k"] / t * 100 if t else 0
        print(f"  {qtype:30s} n={t:3d}  R@{k}={r:.4f}  not_in_pool={not_in:.0f}%  pool_not_top_k={not_top:.0f}%")

    print(f"\n--- Recall Pool Size ---")
    if stats["recall_pool_sizes"]:
        import statistics
        print(f"  Mean: {statistics.mean(stats['recall_pool_sizes']):.1f}")
        print(f"  Median: {statistics.median(stats['recall_pool_sizes']):.1f}")
        print(f"  Min/Max: {min(stats['recall_pool_sizes'])}/{max(stats['recall_pool_sizes'])}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Diagnose LongMemEval-S errors")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-model", default="deepseek-chat")
    parser.add_argument("--embedding-api-key", default=None)
    parser.add_argument("--embedding-api-base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--embedding-api-model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--no-entity-boost", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    asyncio.run(diagnose(
        dataset_path=args.dataset_path,
        use_embedding=not args.no_embedding and bool(args.embedding_api_key),
        use_rerank=args.rerank and bool(args.api_key),
        use_entity_boost=not args.no_entity_boost,
        api_key=args.api_key,
        api_base_url=args.api_base_url,
        api_model=args.api_model,
        embedding_api_key=args.embedding_api_key or args.api_key,
        embedding_api_base_url=args.embedding_api_base_url,
        embedding_api_model=args.embedding_api_model,
        k=args.k,
        limit=args.limit,
        start_index=args.start_index,
    ))


if __name__ == "__main__":
    main()
