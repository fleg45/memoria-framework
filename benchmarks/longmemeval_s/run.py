"""LongMemEval-S benchmark runner for Memoria.

LongMemEval-S (Wu et al., ICLR 2025) evaluates long-term memory retrieval.
Each instance: (sessions, question, question_timestamp, answer).

Dataset: https://github.com/xiaowu0162/LongMemEval

Usage:
    python benchmarks/longmemeval_s/run.py --dataset-path /path/to/data.json \
        --no-embedding --no-llm

    python benchmarks/longmemeval_s/run.py --dataset-path /path/to/data.json \
        --api-key=sk-xxx --embedding-api-key=sk-xxx
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common.loader import create_benchmark_manager
from benchmarks.common.metrics import ndcg_at_k, recall_at_k


def _parse_date(date_str: str) -> "datetime | None":
    """Parse LongMemEval-S date format: '2023/05/30 (Tue) 23:40'.

    Returns timezone-aware UTC datetime for comparison with record created_at.
    """
    try:
        from datetime import datetime, timezone
        # Split into '2023/05/30' and '23:40'
        parts = date_str.rsplit(") ", 1) if ") " in date_str else (date_str, "")
        date_part = parts[0].split(" (")[0] if " (" in parts[0] else parts[0]
        time_part = parts[1] if len(parts) > 1 else "00:00"
        dt = datetime.strptime(f"{date_part} {time_part}".strip(), "%Y/%m/%d %H:%M")
        return dt.replace(tzinfo=timezone.utc)
    except (ValueError, IndexError):
        return None


def _get_time_window(
    question_date_str: str,
    question_type: str,
    haystack_dates: list[str] | None = None,
) -> "tuple[datetime, datetime] | None":
    """Build a time_range for recall based on question type.

    - All types: end = question_date + 12h (exclude post-question content)
    - temporal-reasoning: start = question_date - 3d
    - knowledge-update: start = question_date - 7d
    - multi-session: start = earliest haystack date (wide window)
    - single-session-*: no filter (let keyword + session carry)
    """
    from datetime import datetime, timedelta

    q_dt = _parse_date(question_date_str)
    if q_dt is None:
        return None

    end = q_dt + timedelta(hours=12)

    if question_type == "temporal-reasoning":
        start = q_dt - timedelta(days=3)
    elif question_type == "knowledge-update":
        start = q_dt - timedelta(days=7)
    elif question_type == "multi-session":
        if haystack_dates:
            earliest = None
            for d in haystack_dates:
                dt = _parse_date(d)
                if dt and (earliest is None or dt < earliest):
                    earliest = dt
            start = earliest or q_dt - timedelta(days=14)
        else:
            start = q_dt - timedelta(days=14)
    else:
        # single-session-*: no temporal filter needed
        return None

    return (start, end)


_QUERY_EXPANSION_PROMPT = """Given a question, generate 2-3 keyword-dense search queries that would help find the answer in a conversation history. Include synonyms and alternative phrasings. Return ONLY the queries, one per line, no numbering or explanation.

Question: {question}
Queries:"""


async def _expand_query(
    question: str,
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
) -> str:
    """Expand a question into keyword-rich variants for BM25 search."""
    import asyncio
    import json as _json
    import urllib.request

    prompt = _QUERY_EXPANSION_PROMPT.format(question=question)

    def _call():
        req = urllib.request.Request(
            f"{api_base_url}/chat/completions",
            data=_json.dumps({
                "model": api_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 120,
                "temperature": 0.3,
            }).encode(),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = _json.loads(resp.read())
                return body["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    try:
        expanded = await asyncio.to_thread(_call)
        if expanded:
            variants = [q.strip() for q in expanded.split("\n") if q.strip()]
            return f"{question} {' '.join(variants[:3])}"
    except Exception:
        pass
    return question


async def run_longmemeval_s(
    dataset_path: str,
    use_embedding: bool = False,
    use_llm: bool = False,
    use_temporal_decay: bool = False,
    use_session_agg: bool = False,
    api_key: str | None = None,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    embedding_api_key: str | None = None,
    embedding_api_base_url: str = "https://api.siliconflow.cn/v1",
    embedding_api_model: str = "BAAI/bge-large-zh-v1.5",
    k: int = 5,
    limit: int | None = None,
    output: str | None = None,
) -> dict:
    """Run LongMemEval-S benchmark.

    For each instance:
    1. Store all session messages as memories (with session_id and event_time)
    2. For each question: recall(query) -> compare to ground-truth IDs
    3. Aggregate R@K, NDCG@K
    """
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        instances = data.get("instances", data.get("data", []))
    else:
        instances = data

    if not instances:
        print("No instances found in dataset.")
        return {"error": "empty dataset"}

    if limit:
        instances = instances[:limit]

    print(f"Loaded {len(instances)} instances from {dataset_path}")

    all_recalls = []
    all_ndcg = []
    by_type_recalls: dict[str, list[float]] = {}
    by_type_ndcg: dict[str, list[float]] = {}
    total_questions = 0
    total_store_time = 0.0
    total_recall_time = 0.0
    total_docs_stored = 0

    for inst_idx, instance in enumerate(instances):
        # P2: Fresh manager per instance — eliminates cross-instance noise
        manager = create_benchmark_manager(
            use_embedding=use_embedding,
            use_llm=use_llm,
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

        # Build time window for temporal filtering (P1)
        time_window = _get_time_window(question_date, question_type, haystack_dates)

        # Store all session messages
        memory_id_map: dict[int, str] = {}
        t0 = time.perf_counter()
        turn_idx = 0
        for si, session in enumerate(sessions):
            session_id = session_ids[si] if si < len(session_ids) else f"inst{inst_idx}_s{si}"
            # P1: extract event_time from haystack_dates
            session_date_str = haystack_dates[si] if si < len(haystack_dates) else None
            event_time = _parse_date(session_date_str) if session_date_str else None
            if isinstance(session, list):
                messages = session
            elif isinstance(session, dict):
                messages = session.get("messages", session.get("turns", []))
            else:
                continue
            for msg in messages:
                content = msg.get("content", "")
                if not content and isinstance(msg, str):
                    content = msg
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
        total_store_time += time.perf_counter() - t0
        total_docs_stored += turn_idx

        # Run each question
        t1 = time.perf_counter()
        for q in questions:
            question_text = q.get("question", q.get("q", ""))
            if not question_text:
                continue

            # P3: LLM query expansion — generate keyword variants
            if use_llm and api_key:
                question_text = await _expand_query(
                    question_text, api_key, api_base_url, api_model
                )

            relevant_ids = _find_relevant_ids(
                q, memory_id_map, sessions, session_ids, answer_session_ids
            )

            # S2: temporal decay — only for types where time ordering matters
            ref_time = None
            if use_temporal_decay and question_type in ("temporal-reasoning", "knowledge-update"):
                ref_time = _parse_date(question_date) if question_date else None

            # S3: session aggregation — only for multi-session questions
            agg_by = None
            if use_session_agg and question_type == "multi-session":
                agg_by = "session_id"

            results = await manager.recall(
                query=question_text,
                limit=k * 2,
                time_range=time_window,
                reference_time=ref_time,
                aggregate_by=agg_by,
            )
            retrieved_ids = [r.memory_id for r in results]

            all_recalls.append(recall_at_k(relevant_ids, retrieved_ids, k))
            relevance_scores = {rid: 1.0 for rid in relevant_ids}
            all_ndcg.append(ndcg_at_k(relevance_scores, retrieved_ids, k))
            # Per-type tracking
            qtype = q.get("question_type", question_type or "unknown")
            by_type_recalls.setdefault(qtype, []).append(all_recalls[-1])
            by_type_ndcg.setdefault(qtype, []).append(all_ndcg[-1])
            total_questions += 1
        total_recall_time += time.perf_counter() - t1

        # P2: clean up per-instance store to prevent cross-instance contamination
        await manager.close()

    avg_recall = sum(all_recalls) / len(all_recalls) if all_recalls else 0.0
    avg_ndcg = sum(all_ndcg) / len(all_ndcg) if all_ndcg else 0.0

    by_type_summary = {}
    for qtype, recalls in sorted(by_type_recalls.items()):
        ndcgs = by_type_ndcg.get(qtype, [])
        by_type_summary[qtype] = {
            "count": len(recalls),
            "R@K": round(sum(recalls) / len(recalls), 4),
            "NDCG@K": round(sum(ndcgs) / len(ndcgs), 4),
        }

    result = {
        "dataset": dataset_path,
        "total_instances": len(instances),
        "total_questions": total_questions,
        "k": k,
        "R@K": round(avg_recall, 4),
        "NDCG@K": round(avg_ndcg, 4),
        "by_question_type": by_type_summary,
        "store_time_sec": round(total_store_time, 2),
        "recall_time_sec": round(total_recall_time, 2),
        "config": {"use_embedding": use_embedding, "use_llm": use_llm},
    }
    if total_store_time > 0:
        result["store_docs_per_sec"] = round(total_docs_stored / total_store_time, 1)
    if total_recall_time > 0:
        result["recall_q_per_sec"] = round(total_questions / total_recall_time, 1)

    print(f"\n=== LongMemEval-S Results (k={k}) ===")
    print(f"Questions evaluated: {total_questions}")
    print(f"R@{k}:  {avg_recall:.4f}")
    print(f"NDCG@{k}: {avg_ndcg:.4f}")
    if total_store_time > 0:
        print(f"Store:  {result.get('store_docs_per_sec', 0)} docs/s ({total_store_time:.1f}s)")
    if total_recall_time > 0:
        print(f"Recall: {result.get('recall_q_per_sec', 0)} q/s ({total_recall_time:.1f}s)")
    print("\n--- By Question Type ---")
    for qtype, summary in sorted(by_type_summary.items(), key=lambda x: -x[1]["count"]):
        print(f"  {qtype:30s}  n={summary['count']:3d}  R@{k}={summary['R@K']:.4f}  NDCG@{k}={summary['NDCG@K']:.4f}")

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {output}")

    return result


def _find_relevant_ids(
    question: dict,
    memory_id_map: dict[int, str],
    sessions: list,
    session_ids: list[str] | None = None,
    answer_session_ids: list[str] | None = None,
) -> set[str]:
    """Determine which stored memory IDs are ground-truth relevant for a question.

    Uses three strategies (in order):
    1. explicit relevant_turns from question dict (custom datasets)
    2. has_answer=true flag on individual turns (LongMemEval-S format)
    3. answer_session_ids matching (LongMemEval-S session-level)
    """
    relevant_ids: set[str] = set()

    # Strategy 1: explicit relevant_turns / relevant_turn
    relevant_turns = question.get("relevant_turns", [])
    if not relevant_turns:
        rt = question.get("relevant_turn")
        if rt is not None:
            relevant_turns = [rt]

    for turn in relevant_turns:
        if turn in memory_id_map:
            relevant_ids.add(memory_id_map[turn])

    if relevant_ids:
        return relevant_ids

    # Strategy 2: scan turns for has_answer=true (LongMemEval-S)
    turn_idx = 0
    session_ids = session_ids or []
    answer_session_ids = answer_session_ids or []
    for si, session in enumerate(sessions):
        sid = session_ids[si] if si < len(session_ids) else None
        if isinstance(session, list):
            messages = session
        elif isinstance(session, dict):
            messages = session.get("messages", session.get("turns", []))
        else:
            turn_idx += 0
            continue

        for msg in messages:
            if isinstance(msg, dict) and msg.get("has_answer"):
                relevant_ids.add(memory_id_map[turn_idx])
            turn_idx += 1

    if relevant_ids:
        return relevant_ids

    # Strategy 3: fall back to answer_session_ids
    if answer_session_ids:
        turn_idx = 0
        for si, session in enumerate(sessions):
            sid = session_ids[si] if si < len(session_ids) else None
            if sid in answer_session_ids:
                if isinstance(session, list):
                    messages = session
                elif isinstance(session, dict):
                    messages = session.get("messages", session.get("turns", []))
                else:
                    continue
                for ti in range(len(messages)):
                    idx = turn_idx + ti
                    if idx in memory_id_map:
                        relevant_ids.add(memory_id_map[idx])
            turn_idx += len(messages) if isinstance(session, (list,)) else len(
                session.get("messages", session.get("turns", [])) if isinstance(session, dict) else []
            )

    # Strategy 4: relevant_session (custom datasets)
    if not relevant_ids:
        relevant_session = question.get("relevant_session")
        if relevant_session is not None:
            turn_offset = 0
            for si, session in enumerate(sessions):
                if isinstance(session, list):
                    messages = session
                elif isinstance(session, dict):
                    messages = session.get("messages", session.get("turns", []))
                else:
                    continue
                if si == relevant_session:
                    for ti in range(len(messages)):
                        idx = turn_offset + ti
                        if idx in memory_id_map:
                            relevant_ids.add(memory_id_map[idx])
                    break
                turn_offset += len(messages)

    return relevant_ids


def main():
    parser = argparse.ArgumentParser(description="LongMemEval-S benchmark for Memoria")
    parser.add_argument("--dataset-path", required=True, help="Path to LongMemEval-S JSON dataset")
    parser.add_argument("--api-key", default=None, help="LLM API key")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-model", default="deepseek-chat")
    parser.add_argument("--embedding-api-key", default=None)
    parser.add_argument("--embedding-api-base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--embedding-api-model", default="BAAI/bge-large-zh-v1.5")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-temporal-decay", action="store_true", help="Disable S2 temporal decay weighting")
    parser.add_argument("--no-session-agg", action="store_true", help="Disable S3 session-level aggregation")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    asyncio.run(
        run_longmemeval_s(
            dataset_path=args.dataset_path,
            use_embedding=not args.no_embedding and bool(args.embedding_api_key),
            use_llm=not args.no_llm and bool(args.api_key),
            use_temporal_decay=not args.no_temporal_decay,
            use_session_agg=not args.no_session_agg,
            api_key=args.api_key,
            api_base_url=args.api_base_url,
            api_model=args.api_model,
            embedding_api_key=args.embedding_api_key or args.api_key,
            embedding_api_base_url=args.embedding_api_base_url,
            embedding_api_model=args.embedding_api_model,
            k=args.k,
            limit=args.limit,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
