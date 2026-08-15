"""Multi-round benchmark runner with statistical averaging.

Runs the same benchmark config N times and reports mean ± 95% CI
to account for LLM API variance.

Usage:
    python benchmarks/multi_round.py --dataset-path data/longmemeval_s_cleaned.json \\
        --api-key=sk-xxx --rerank --cross-encoder --rounds 3
"""

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.longmemeval_s.run import run_longmemeval_s


def _mean_ci(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """Compute mean and confidence interval using t-distribution.

    Returns (mean, ci_half_width, ci_lower, ci_upper).
    For n=1, returns 0 CI half-width.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0, mean, mean

    # Sample standard deviation
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(variance)

    # t-distribution critical values for 95% CI
    # Pre-computed for n=2..10
    t_critical = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776,
        6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
    }
    t = t_critical.get(n, 1.96)  # fallback to z for large n

    half_width = t * std / math.sqrt(n)
    return mean, half_width, mean - half_width, mean + half_width


async def run_multi_round(
    dataset_path: str,
    rounds: int = 3,
    output_dir: str | None = None,
    **kwargs,
) -> dict:
    """Run benchmark multiple rounds and aggregate statistics.

    Keyword arguments are passed directly to run_longmemeval_s().
    """
    round_results: list[dict] = []
    overall_r: list[float] = []
    overall_ndcg: list[float] = []
    by_type_r: dict[str, list[float]] = {}
    by_type_ndcg: dict[str, list[float]] = {}

    print(f"{'='*65}")
    print(f"Multi-Round Benchmark: {rounds} rounds")
    print(f"{'='*65}")
    print(f"Dataset: {dataset_path}")
    print(f"Config: rerank={kwargs.get('use_rerank', False)}, "
          f"CE={kwargs.get('use_cross_encoder', False)}, "
          f"model={kwargs.get('cross_encoder_model', 'N/A')}")
    print()

    for r in range(rounds):
        print(f"\n{'─'*65}")
        print(f"ROUND {r + 1}/{rounds}")
        print(f"{'─'*65}")

        t0 = time.perf_counter()
        result = await run_longmemeval_s(dataset_path=dataset_path, **kwargs)
        elapsed = time.perf_counter() - t0

        round_results.append(result)
        overall_r.append(result["R@K"])
        overall_ndcg.append(result["NDCG@K"])

        for qtype, summary in result.get("by_question_type", {}).items():
            by_type_r.setdefault(qtype, []).append(summary["R@K"])
            by_type_ndcg.setdefault(qtype, []).append(summary["NDCG@K"])

        print(f"  Round {r + 1} complete in {elapsed/60:.1f}min: "
              f"R@{kwargs.get('k', 5)}={result['R@K']:.4f}, "
              f"NDCG@{kwargs.get('k', 5)}={result['NDCG@K']:.4f}")

        # Save per-round result
        if output_dir:
            out_path = Path(output_dir) / f"round_{r + 1}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

    # ── Aggregate Report ──
    k = kwargs.get("k", 5)
    print(f"\n{'='*65}")
    print(f"MULTI-ROUND AGGREGATE RESULTS ({rounds} rounds)")
    print(f"{'='*65}")

    r_mean, r_ci, r_lo, r_hi = _mean_ci(overall_r)
    n_mean, n_ci, n_lo, n_hi = _mean_ci(overall_ndcg)

    print(f"\nOverall:")
    print(f"  R@{k}:   {r_mean:.4f} ± {r_ci:.4f}  [{r_lo:.4f}, {r_hi:.4f}]")
    print(f"  NDCG@{k}: {n_mean:.4f} ± {n_ci:.4f}  [{n_lo:.4f}, {n_hi:.4f}]")
    if rounds > 1:
        print(f"  R@{k} per-round: {' | '.join(f'{v:.4f}' for v in overall_r)}")
        print(f"  NDCG@{k} per-round: {' | '.join(f'{v:.4f}' for v in overall_ndcg)}")

    print(f"\nPer-Type:")
    print(f"  {'Type':<28s} {'n':>4s}  {'R@K mean':>10s}  {'95% CI':>14s}  {'Per-round':>s}")
    print(f"  {'─'*28} {'─'*4}  {'─'*10}  {'─'*14}  {'─'*30}")

    per_type_agg = {}
    for qtype in sorted(by_type_r, key=lambda x: -len(by_type_r[x])):
        r_vals = by_type_r[qtype]
        n_vals = by_type_ndcg.get(qtype, [])
        r_m, r_c, r_l, r_h = _mean_ci(r_vals)
        n_m, n_c, n_l, n_h = _mean_ci(n_vals)
        r_str = ' | '.join(f'{v:.4f}' for v in r_vals)

        print(f"  {qtype:<28s} {len(r_vals):4d}  {r_m:10.4f}  [{r_l:.4f}, {r_h:.4f}]  {r_str}")

        per_type_agg[qtype] = {
            "count": len(r_vals),
            "R@K_mean": round(r_m, 4),
            "R@K_ci_half": round(r_c, 4),
            "R@K_ci_lower": round(r_l, 4),
            "R@K_ci_upper": round(r_h, 4),
            "R@K_per_round": [round(v, 4) for v in r_vals],
            "NDCG@K_mean": round(n_m, 4),
            "NDCG@K_ci_half": round(n_c, 4),
            "NDCG@K_ci_lower": round(n_l, 4),
            "NDCG@K_ci_upper": round(n_h, 4),
        }

    aggregate = {
        "rounds": rounds,
        "k": k,
        "overall": {
            "R@K_mean": round(r_mean, 4),
            "R@K_ci_half": round(r_ci, 4),
            "R@K_ci_lower": round(r_lo, 4),
            "R@K_ci_upper": round(r_hi, 4),
            "R@K_per_round": [round(v, 4) for v in overall_r],
            "NDCG@K_mean": round(n_mean, 4),
            "NDCG@K_ci_half": round(n_ci, 4),
            "NDCG@K_ci_lower": round(n_lo, 4),
            "NDCG@K_ci_upper": round(n_hi, 4),
            "NDCG@K_per_round": [round(v, 4) for v in overall_ndcg],
        },
        "by_type": per_type_agg,
    }

    if output_dir:
        out_path = Path(output_dir) / "aggregate.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(aggregate, f, indent=2, ensure_ascii=False)
        print(f"\nAggregate results saved to {out_path}")

    return aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Multi-round benchmark with statistical averaging"
    )
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-dir", default=None,
                       help="Directory to save per-round and aggregate JSON")
    # Same args as run.py
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-model", default="deepseek-chat")
    parser.add_argument("--embedding-api-key", default=None)
    parser.add_argument("--embedding-api-base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--embedding-api-model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--temporal-decay", action="store_true")
    parser.add_argument("--no-session-agg", action="store_true")
    parser.add_argument("--no-entity-boost", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--cross-encoder", action="store_true")
    parser.add_argument("--cross-encoder-model",
                       default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    asyncio.run(run_multi_round(
        dataset_path=args.dataset_path,
        rounds=args.rounds,
        output_dir=args.output_dir,
        use_embedding=not args.no_embedding and bool(args.embedding_api_key),
        use_llm=not args.no_llm and bool(args.api_key),
        use_temporal_decay=args.temporal_decay,
        use_session_agg=not args.no_session_agg,
        use_entity_boost=not args.no_entity_boost,
        use_rerank=args.rerank and bool(args.api_key),
        use_cross_encoder=args.cross_encoder,
        cross_encoder_model=args.cross_encoder_model,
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
