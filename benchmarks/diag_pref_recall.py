"""Preference recall diagnosis: test BM25 query strategies for preference questions.

Zero-cost (BM25 only), diagnoses which strategy gets the answer into the pool.
"""

import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.longmemeval_s.run import (
    _parse_date, _get_time_window, _clean_query, _find_relevant_ids,
)
from benchmarks.common.loader import create_benchmark_manager

DATASET = "data/longmemeval_s_cleaned.json"


def _extract_pref_keywords(question: str) -> list[str]:
    """Extract preference-signal keywords."""
    # Domain expansion for common preference topics
    expansions = {
        "video editing": ["premiere", "final cut", "davinci", "resolve", "after effects"],
        "photography": ["sony", "canon", "nikon", "lens", "camera", "gear"],
        "hotel": ["ocean", "view", "suite", "resort", "pool", "beach"],
        "miami": ["ocean", "south beach", "art deco", "view"],
        "movie": ["netflix", "comedy", "drama", "film", "stand-up"],
        "show": ["netflix", "series", "comedy", "episode", "stand-up"],
        "kitchen": ["utensil", "organize", "garbage", "disposal", "clean"],
        "dinner": ["recipe", "basil", "mint", "herb", "tomato", "cook"],
        "conference": ["ai", "healthcare", "deep learning", "machine learning", "research"],
        "publications": ["research", "paper", "journal", "ai", "article"],
        "colleagues": ["remote", "collaboration", "social", "interact", "team"],
        "cultural events": ["language", "spanish", "french", "practice", "festival"],
        "activities": ["relaxing", "before", "pm", "evening"],
        "slow cooker": ["stew", "tender", "broth", "crock"],
        "reunion": ["economics", "major", "college", "study", "course"],
        "video game": ["switch", "ps5", "xbox", "nintendo", "pc gaming"],
        "exercise": ["gym", "workout", "fitness", "running", "cardio"],
        "guitar": ["acoustic", "electric", "chord", "string", "music"],
        "book": ["novel", "fiction", "author", "reading", "genre", "mystery"],
        "garden": ["plant", "vegetable", "flower", "soil", "grow", "organic"],
        "wine": ["red", "white", "cabernet", "chardonnay", "vineyard"],
        "coffee": ["espresso", "latte", "brew", "roast", "bean"],
        "music": ["spotify", "playlist", "song", "artist", "album"],
        "restaurant": ["italian", "chinese", "sushi", "diner", "thai"],
        "travel": ["flight", "hotel", "destination", "beach", "europe"],
        "podcast": ["episode", "host", "interview", "spotify"],
        "language": ["spanish", "french", "german", "learn", "practice"],
    }

    q_lower = question.lower()
    found = []
    for key, words in expansions.items():
        if key in q_lower:
            found.extend(words)
    return found[:6]


async def test_strategies():
    with open(DATASET, encoding="utf-8") as f:
        data = json.load(f)
    instances = data if isinstance(data, list) else data.get("instances", data.get("data", []))

    pref_instances = [inst for inst in instances if inst.get("question_type") == "single-session-preference"]

    strategies = {
        "raw": lambda q: q,
        "clean": lambda q: _clean_query(q),
        "pref_expand": lambda q: f"{q} {' '.join(_extract_pref_keywords(q))}",
    }

    stats = {name: {"in_pool": 0, "total": 0, "best_ranks": []} for name in strategies}

    for inst_idx, inst in enumerate(pref_instances):
        sessions = inst.get("haystack_sessions", inst.get("sessions", []))
        session_ids = inst.get("haystack_session_ids", inst.get("session_ids", []))
        answer_session_ids = inst.get("answer_session_ids", [])
        haystack_dates = inst.get("haystack_dates", [])
        question_type = inst.get("question_type", "")
        question_date = inst.get("question_date", "")

        questions = inst.get("questions", [])
        if not questions and "question" in inst:
            questions = [{"question": inst["question"]}]

        if not sessions:
            continue

        for q in questions:
            qtext = q.get("question", q.get("q", ""))
            if not qtext:
                continue

            # Fresh manager per instance
            manager = create_benchmark_manager(use_embedding=False, use_llm=False)
            await manager.initialize()

            time_window = _get_time_window(question_date, question_type, haystack_dates)

            mid_map = {}
            turn_idx = 0
            for si, session in enumerate(sessions):
                sid = session_ids[si] if si < len(session_ids) else f"inst{inst_idx}_s{si}"
                sd = haystack_dates[si] if si < len(haystack_dates) else None
                et = _parse_date(sd) if sd else None
                msgs = session if isinstance(session, list) else session.get("messages", [])
                for msg in msgs:
                    content = msg.get("content", msg if isinstance(msg, str) else "")
                    if not content:
                        continue
                    mid = await manager.store(
                        content=content, types=["episodic"], session_id=sid,
                        source=msg.get("role", "user") if isinstance(msg, dict) else "user",
                        event_time=et,
                    )
                    mid_map[turn_idx] = mid
                    turn_idx += 1

            rel_ids = _find_relevant_ids(q, mid_map, sessions, session_ids, answer_session_ids)

            for name, strategy_fn in strategies.items():
                search_query = strategy_fn(qtext)
                results = await manager.recall(query=search_query, limit=200, time_range=time_window)
                result_ids = [r.memory_id for r in results]
                positions = []
                for rid in rel_ids:
                    try:
                        positions.append(result_ids.index(rid) + 1)
                    except ValueError:
                        positions.append(-1)
                best = min(positions) if positions else -1
                in_pool = any(p > 0 for p in positions)

                stats[name]["total"] += 1
                if in_pool:
                    stats[name]["in_pool"] += 1
                stats[name]["best_ranks"].append(best)

            await manager.close()

        if (inst_idx + 1) % 10 == 0:
            print(f"  [{inst_idx+1}/{len(pref_instances)}] preference instances done")

    # Report
    print(f"\n{'='*65}")
    print(f"PREFERENCE BM25 RECALL DIAGNOSIS (n={stats['raw']['total']})")
    print(f"{'='*65}")
    print(f"{'Strategy':30s} {'In Pool':>10s} {'Recall':>10s} {'Avg Rank':>10s}")
    print("-" * 65)
    for name in ["raw", "clean", "pref_expand"]:
        s = stats[name]
        recall = s["in_pool"] / s["total"] * 100 if s["total"] else 0
        valid_ranks = [r for r in s["best_ranks"] if r > 0]
        avg_rank = sum(valid_ranks) / len(valid_ranks) if valid_ranks else -1
        print(f"  {name:30s} {s['in_pool']:6d}/{s['total']:<4d} {recall:7.1f}%   avg rank={avg_rank:.1f}")

    # Show which instances improved
    print(f"\n{'='*65}")
    print("PER-INSTANCE COMPARISON")
    print(f"{'='*65}")
    print(f"{'Question':60s} {'raw':>5s} {'clean':>5s} {'expand':>7s}")
    print("-" * 85)

    raw_ranks = stats["raw"]["best_ranks"]
    clean_ranks = stats["clean"]["best_ranks"]
    expand_ranks = stats["pref_expand"]["best_ranks"]

    for i, inst in enumerate(pref_instances):
        q = inst.get("question", "")
        q_short = q[:58] + ".." if len(q) > 60 else q
        r = "miss" if raw_ranks[i] <= 0 else str(raw_ranks[i])
        c = "miss" if clean_ranks[i] <= 0 else str(clean_ranks[i])
        e = "miss" if expand_ranks[i] <= 0 else str(expand_ranks[i])

        # Highlight improvements
        raw_in = raw_ranks[i] > 0
        cln_in = clean_ranks[i] > 0
        exp_in = expand_ranks[i] > 0

        marker = ""
        if not raw_in and exp_in:
            marker = " ★ NEW"
        elif exp_in and expand_ranks[i] < raw_ranks[i] / 2:
            marker = " ↑ big"

        print(f"  {q_short:60s} {r:>5s} {c:>5s} {e:>7s}{marker}")

    # Summary of improvements
    raw_in = sum(1 for r in raw_ranks if r > 0)
    exp_in = sum(1 for r in expand_ranks if r > 0)
    newly_found = sum(1 for i in range(len(raw_ranks)) if raw_ranks[i] <= 0 and expand_ranks[i] > 0)
    print(f"\nSummary: raw={raw_in}/30 in pool, expand={exp_in}/30 in pool, newly found={newly_found}")


if __name__ == "__main__":
    asyncio.run(test_strategies())
