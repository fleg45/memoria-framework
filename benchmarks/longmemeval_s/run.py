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


async def run_longmemeval_s(
    dataset_path: str,
    use_embedding: bool = False,
    use_llm: bool = False,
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

    all_recalls = []
    all_ndcg = []
    total_questions = 0
    total_store_time = 0.0
    total_recall_time = 0.0
    total_docs_stored = 0

    for inst_idx, instance in enumerate(instances):
        sessions = instance.get("sessions", instance.get("S", instance.get("dialog", [])))
        questions = instance.get("questions", [])

        if not questions and "question" in instance:
            questions = [{
                "question": instance["question"],
                "timestamp": instance.get("t_q", instance.get("question_timestamp")),
                "answer": instance.get("a", instance.get("answer", "")),
            }]

        if not sessions:
            continue

        # Store all session messages
        memory_id_map: dict[int, str] = {}
        t0 = time.perf_counter()
        turn_idx = 0
        for session in sessions:
            session_id = session.get("session_id", f"inst{inst_idx}")
            messages = session.get("messages", session.get("turns", []))
            for msg in messages:
                content = msg.get("content", "")
                if not content:
                    continue
                mid = await manager.store(
                    content=content,
                    types=["episodic"],
                    session_id=session_id,
                    source=msg.get("role", "user"),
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

            relevant_ids = _find_relevant_ids(q, memory_id_map, sessions)

            results = await manager.recall(query=question_text, limit=k * 2)
            retrieved_ids = [r.memory_id for r in results]

            all_recalls.append(recall_at_k(relevant_ids, retrieved_ids, k))
            relevance_scores = {rid: 1.0 for rid in relevant_ids}
            all_ndcg.append(ndcg_at_k(relevance_scores, retrieved_ids, k))
            total_questions += 1
        total_recall_time += time.perf_counter() - t1

    await manager.close()

    avg_recall = sum(all_recalls) / len(all_recalls) if all_recalls else 0.0
    avg_ndcg = sum(all_ndcg) / len(all_ndcg) if all_ndcg else 0.0

    result = {
        "dataset": dataset_path,
        "total_instances": len(instances),
        "total_questions": total_questions,
        "k": k,
        "R@K": round(avg_recall, 4),
        "NDCG@K": round(avg_ndcg, 4),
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

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {output}")

    return result


def _find_relevant_ids(
    question: dict, memory_id_map: dict[int, str], sessions: list
) -> set[str]:
    """Determine which stored memory IDs are ground-truth relevant for a question."""
    relevant_ids: set[str] = set()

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

    relevant_session = question.get("relevant_session")
    if relevant_session is not None:
        turn_offset = 0
        for si, session in enumerate(sessions):
            messages = session.get("messages", session.get("turns", []))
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
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    asyncio.run(
        run_longmemeval_s(
            dataset_path=args.dataset_path,
            use_embedding=not args.no_embedding and bool(args.embedding_api_key),
            use_llm=not args.no_llm and bool(args.api_key),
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
