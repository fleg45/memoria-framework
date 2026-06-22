"""Run Memoria benchmark on the custom Chinese dataset.

Usage:
    python benchmarks/custom_chinese/run.py \
        --dataset-path=benchmarks/custom_chinese/dataset.json \
        --no-embedding --no-llm

    python benchmarks/custom_chinese/run.py \
        --dataset-path=benchmarks/custom_chinese/dataset.json \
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


async def run_custom_chinese(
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
    output: str | None = None,
) -> dict:
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    scenarios = data.get("scenarios", [])
    if not scenarios:
        print("No scenarios found.")
        return {"error": "empty dataset"}

    print(f"Loaded {len(scenarios)} scenarios from {dataset_path}")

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

    for scenario in scenarios:
        dialog = scenario.get("dialog", [])
        questions = scenario.get("questions", [])

        # Store all dialog turns
        memory_id_map: dict[int, str] = {}
        t0 = time.perf_counter()
        for msg in dialog:
            content = msg.get("content", "")
            if not content:
                continue
            mid = await manager.store(
                content=content,
                types=["episodic"],
                session_id=scenario.get("id", "default"),
                source=msg.get("role", "user"),
            )
            memory_id_map[msg.get("turn", 0)] = mid
        total_store_time += time.perf_counter() - t0

        # Run each question
        t1 = time.perf_counter()
        for q in questions:
            question_text = q.get("question", "")
            if not question_text:
                continue

            # Build relevant IDs from relevant_turn
            relevant_ids: set[str] = set()
            rt = q.get("relevant_turn")
            if rt is not None and rt in memory_id_map:
                relevant_ids.add(memory_id_map[rt])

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
        "dataset": "custom_chinese",
        "total_scenarios": len(scenarios),
        "total_questions": total_questions,
        "k": k,
        "R@K": round(avg_recall, 4),
        "NDCG@K": round(avg_ndcg, 4),
        "store_time_sec": round(total_store_time, 2),
        "recall_time_sec": round(total_recall_time, 2),
        "config": {"use_embedding": use_embedding, "use_llm": use_llm},
    }

    print(f"\n=== Custom Chinese Benchmark (k={k}) ===")
    print(f"Scenarios: {len(scenarios)}, Questions: {total_questions}")
    print(f"R@{k}:  {avg_recall:.4f}")
    print(f"NDCG@{k}: {avg_ndcg:.4f}")

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Custom Chinese memory benchmark for Memoria")
    parser.add_argument("--dataset-path", required=True, help="Path to dataset JSON")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-model", default="deepseek-chat")
    parser.add_argument("--embedding-api-key", default=None)
    parser.add_argument("--embedding-api-base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--embedding-api-model", default="BAAI/bge-large-zh-v1.5")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    asyncio.run(
        run_custom_chinese(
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
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
