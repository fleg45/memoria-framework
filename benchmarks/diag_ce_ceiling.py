"""CE ceiling diagnosis — measure CE-only ranking quality with working CE.

D2 (7/3) measured CE ceiling=91.8% and CE-only R@5=55.8%, but CE was silently
broken (transformers 5.12.1 + PyTorch 2.3.1 incompatibility). This script
re-measures with the confirmed-working CE (PyTorch 2.12.0).

Key metrics:
- CE ceiling: % of answers present in CE-ranked top-N pool (default N=30)
- CE-only R@5: % of answers in CE top-5 (no LLM rerank)
- Answer rank distribution in CE output
- BM25 recall vs CE ceiling gap
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common.loader import create_benchmark_manager
from benchmarks.longmemeval_s.run import (
    _parse_date,
    _get_time_window,
    _cross_encoder_rerank,
    _get_time_prefix,
    _get_ku_update_prefix,
    _find_relevant_ids,
    _clean_query,
)


async def diagnose_ce_ceiling(
    dataset_path: str,
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
    ce_pool_size: int = 30,
    k: int = 5,
    limit: int | None = None,
    start_index: int = 0,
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

    print(f"CE Ceiling Diagnosis: {len(instances)} instances")
    print(f"CE model: {cross_encoder_model}")
    print(f"CE pool size: {ce_pool_size}")
    print()

    stats = {
        "total": 0,
        "bm25_miss": 0,               # Answer not in BM25 recall pool
        "ce_miss": 0,                 # Answer in BM25 but dropped by CE from top-N pool
        "ce_hit": 0,                  # Answer survives CE → in CE top-N
        "ce_top1": 0, "ce_top3": 0, "ce_top5": 0, "ce_top10": 0,
        "answer_ranks_bm25": [],      # BM25 rank of answer (when in pool)
        "answer_ranks_ce": [],        # CE rank of answer (when in CE pool)
        "by_type": defaultdict(lambda: {
            "total": 0, "bm25_miss": 0, "ce_miss": 0, "ce_hit": 0,
            "ce_top1": 0, "ce_top3": 0, "ce_top5": 0, "ce_top10": 0,
        }),
    }

    for inst_idx, instance in enumerate(instances):
        manager = create_benchmark_manager(
            use_embedding=False,
            use_llm=False,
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

        # Store all session messages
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

        # Run each question
        for q in questions:
            question_text = q.get("question", q.get("q", ""))
            if not question_text:
                continue

            qtype = q.get("question_type", question_type or "unknown")
            relevant_ids = _find_relevant_ids(
                q, memory_id_map, sessions, session_ids, answer_session_ids
            )
            if not relevant_ids:
                continue

            stats["total"] += 1
            bt = stats["by_type"][qtype]
            bt["total"] += 1

            # Clean query for BM25 (same as V4 run.py)
            if qtype == "single-session-preference":
                search_query = question_text
            else:
                search_query = _clean_query(question_text)

            # BM25 recall — wide pool to measure true CE ceiling
            if qtype == "temporal-reasoning":
                recall_limit = max(k * 25, ce_pool_size * 5)  # 150
            elif qtype == "multi-session":
                recall_limit = max(k * 36, ce_pool_size * 6)  # 180
            elif qtype == "single-session-preference":
                recall_limit = max(k * 30, ce_pool_size * 5)  # 150
            elif qtype == "knowledge-update":
                recall_limit = max(k * 12, ce_pool_size * 3)  # 90
            elif qtype in ("code-architecture", "code-convention",
                           "code-location", "api-signature", "bug-fix"):
                recall_limit = max(k * 25, ce_pool_size * 5)
            else:
                recall_limit = max(k * 10, ce_pool_size * 3)  # 90

            results = await manager.recall(
                query=search_query,
                limit=recall_limit,
                time_range=time_window,
            )

            # Find answer rank in BM25 results
            bm25_rank = None
            for rank, r in enumerate(results):
                if r.memory_id in relevant_ids:
                    bm25_rank = rank
                    break

            if bm25_rank is None:
                stats["bm25_miss"] += 1
                bt["bm25_miss"] += 1
                continue

            stats["answer_ranks_bm25"].append(bm25_rank)

            # Apply CE rerank (same logic as V4 run.py)
            ce_prefixes = None
            msgr_chars = 350  # default
            if qtype in ("multi-session", "knowledge-update",
                         "code-architecture", "code-convention",
                         "code-location", "api-signature", "bug-fix"):
                msgr_chars = 700
            elif qtype == "temporal-reasoning":
                msgr_chars = 400

            if qtype == "knowledge-update":
                ce_ref_time = _parse_date(question_date) if question_date else None
                q_session_id = q.get("session_id", "")
                ce_prefixes = []
                for r in results:
                    prefix = ""
                    if ce_ref_time is not None:
                        prefix = _get_time_prefix(
                            getattr(r, "event_time", None),
                            ce_ref_time,
                            getattr(r, "session_id", "") or "",
                            q_session_id,
                        )
                    prefix += _get_ku_update_prefix(str(r.content))
                    ce_prefixes.append(prefix)
            elif qtype == "temporal-reasoning":
                ce_ref_time = _parse_date(question_date) if question_date else None
                if ce_ref_time is not None:
                    q_session_id = q.get("session_id", "")
                    ce_prefixes = [
                        _get_time_prefix(
                            getattr(r, "event_time", None),
                            ce_ref_time,
                            getattr(r, "session_id", "") or "",
                            q_session_id,
                        )
                        for r in results
                    ]

            ce_results = _cross_encoder_rerank(
                question_text, results, model_name=cross_encoder_model,
                max_chars_per_msg=msgr_chars, content_prefixes=ce_prefixes,
            )

            # Find answer rank in CE output
            ce_rank = None
            for rank, r in enumerate(ce_results):
                if r.memory_id in relevant_ids:
                    ce_rank = rank
                    break

            if ce_rank is not None:
                stats["answer_ranks_ce"].append(ce_rank)
                if ce_rank < ce_pool_size:
                    stats["ce_hit"] += 1
                    bt["ce_hit"] += 1
                    if ce_rank < 1:
                        stats["ce_top1"] += 1
                        bt["ce_top1"] += 1
                    if ce_rank < 3:
                        stats["ce_top3"] += 1
                        bt["ce_top3"] += 1
                    if ce_rank < 5:
                        stats["ce_top5"] += 1
                        bt["ce_top5"] += 1
                    if ce_rank < 10:
                        stats["ce_top10"] += 1
                        bt["ce_top10"] += 1
                else:
                    stats["ce_miss"] += 1
                    bt["ce_miss"] += 1
            else:
                stats["ce_miss"] += 1
                bt["ce_miss"] += 1

        await manager.close()

        if (inst_idx + 1) % 50 == 0:
            t = stats["total"]
            print(f"  [{inst_idx + 1}/{len(instances)}] n={t} "
                  f"BM25 recall={1 - stats['bm25_miss'] / t:.3f} "
                  f"CE ceiling={stats['ce_hit'] / t:.3f} "
                  f"CE-only R@5={stats['ce_top5'] / t:.3f}")

    # ── Report ──
    t = stats["total"]
    print(f"\n{'='*65}")
    print(f"CE Ceiling Diagnosis (k={k}, CE pool={ce_pool_size})")
    print(f"{'='*65}")
    print(f"Instances evaluated: {t}")
    print(f"CE model: {cross_encoder_model}")
    print()

    bm25_recall = 1 - stats["bm25_miss"] / t
    ce_ceiling = stats["ce_hit"] / t
    ce_only_r5 = stats["ce_top5"] / t

    print(f"BM25 recall ceiling:  {bm25_recall:.4f} ({t - stats['bm25_miss']}/{t})")
    print(f"CE ceiling (top-{ce_pool_size}): {ce_ceiling:.4f} ({stats['ce_hit']}/{t})")
    print(f"CE-only R@{k}:         {ce_only_r5:.4f} ({stats['ce_top5']}/{t})")
    print(f"CE-only R@1: {stats['ce_top1'] / t:.4f}  R@3: {stats['ce_top3'] / t:.4f}  R@10: {stats['ce_top10'] / t:.4f}")
    print()

    # Loss breakdown
    bm25_loss = stats["bm25_miss"] / t
    ce_loss = stats["ce_miss"] / t
    print(f"Loss breakdown:")
    print(f"  BM25 miss (not recalled):        {bm25_loss:.4f} ({stats['bm25_miss']}/{t})")
    print(f"  CE miss (recalled but dropped):  {ce_loss:.4f} ({stats['ce_miss']}/{t})")
    print(f"  CE pass (in CE top-{ce_pool_size}):      {ce_ceiling:.4f} ({stats['ce_hit']}/{t})")
    print()

    # Per-type breakdown
    print(f"{'─'*65}")
    print(f"{'Type':<28s} {'n':>4s}  {'BM25 recall':>11s}  {'CE ceil':>8s}  {'CE R@5':>7s}  {'CE R@1':>7s}")
    print(f"{'─'*65}")
    for qtype in sorted(stats["by_type"], key=lambda x: -stats["by_type"][x]["total"]):
        bt = stats["by_type"][qtype]
        nt = bt["total"]
        bm25_r = 1 - bt["bm25_miss"] / nt if nt else 0
        ce_c = bt["ce_hit"] / nt if nt else 0
        ce_r5 = bt["ce_top5"] / nt if nt else 0
        ce_r1 = bt["ce_top1"] / nt if nt else 0
        print(f"  {qtype:<28s} {nt:4d}  {bm25_r:11.4f}  {ce_c:8.4f}  {ce_r5:7.4f}  {ce_r1:7.4f}")

    # Rank distribution
    if stats["answer_ranks_bm25"]:
        print(f"\n{'─'*65}")
        print(f"BM25 answer rank distribution ({len(stats['answer_ranks_bm25'])} in-pool):")
        ranks = stats["answer_ranks_bm25"]
        print(f"  Mean={statistics.mean(ranks):.1f}  Median={statistics.median(ranks):.1f}  "
              f"Min={min(ranks)}  Max={max(ranks)}")
        buckets = [(0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 9999)]
        for lo, hi in buckets:
            cnt = sum(1 for r in ranks if lo <= r < hi)
            label = f"[{lo}, {hi})" if hi < 9999 else f">={lo}"
            print(f"    {label:12s}: {cnt:4d} ({cnt / len(ranks) * 100:5.1f}%)")

    if stats["answer_ranks_ce"]:
        print(f"\nCE answer rank distribution ({len(stats['answer_ranks_ce'])} in-pool):")
        ranks_ce = stats["answer_ranks_ce"]
        print(f"  Mean={statistics.mean(ranks_ce):.1f}  Median={statistics.median(ranks_ce):.1f}  "
              f"Min={min(ranks_ce)}  Max={max(ranks_ce)}")
        for lo, hi in buckets:
            cnt = sum(1 for r in ranks_ce if lo <= r < hi)
            label = f"[{lo}, {hi})" if hi < 9999 else f">={lo}"
            print(f"    {label:12s}: {cnt:4d} ({cnt / len(ranks_ce) * 100:5.1f}%)")

    print(f"\n{'='*65}")
    print(f"Summary: CE ceiling={ce_ceiling:.4f}, CE-only R@5={ce_only_r5:.4f}")
    print(f"Max possible R@5 with perfect LLM = CE ceiling = {ce_ceiling:.4f}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="CE ceiling diagnosis")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--cross-encoder-model",
                       default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    parser.add_argument("--ce-pool-size", type=int, default=30,
                       help="CE top-N pool size (default: 30, same as V4)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    asyncio.run(diagnose_ce_ceiling(
        dataset_path=args.dataset_path,
        cross_encoder_model=args.cross_encoder_model,
        ce_pool_size=args.ce_pool_size,
        k=args.k,
        limit=args.limit,
        start_index=args.start_index,
    ))


if __name__ == "__main__":
    main()
