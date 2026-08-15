"""KU LLM ranking diagnosis: find why LLM loses 28.3pp on knowledge-update.

Analyzes CE candidates and LLM outputs for KU questions.
Zero-cost for analysis (reads existing CE diagnosis data).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATASET = "data/longmemeval_s_cleaned.json"
CE_DIAG = "data/ce_diagnosis.json"


def main():
    with open(DATASET, encoding="utf-8") as f:
        data = json.load(f)
    instances = data if isinstance(data, list) else data.get("instances", data.get("data", []))

    with open(CE_DIAG, encoding="utf-8") as f:
        ce_data = json.load(f)

    ce_details = ce_data.get("details", [])
    # Build lookup: inst_idx -> CE result
    ce_by_inst = {}
    for d in ce_details:
        key = d["inst_idx"]
        ce_by_inst.setdefault(key, [])
        ce_by_inst[key].append(d)

    ku_instances = [(i, inst) for i, inst in enumerate(instances)
                    if inst.get("question_type") == "knowledge-update"]

    print(f"KU instances: {len(ku_instances)}")
    print(f"CE diagnostic entries: {len(ce_details)}")

    # Analyze: for each KU instance, check CE position of answer
    recall_lost = 0
    ce_lost = 0
    ce_ok = 0
    ce_positions = []

    for inst_idx, inst in ku_instances:
        ce_results = ce_by_inst.get(inst_idx, [])
        for cr in ce_results:
            stage = cr["stage"]
            if stage == "recall_lost":
                recall_lost += 1
            elif stage == "ce_lost":
                ce_lost += 1
                ce_positions.append(cr.get("ce_best", -1))
            elif stage == "ce_ok":
                ce_ok += 1
                ce_positions.append(cr.get("ce_best", -1))

    print(f"\n=== KU CE Diagnosis ===")
    print(f"Recall lost: {recall_lost}/{len(ku_instances)} ({recall_lost/len(ku_instances)*100:.1f}%)")
    print(f"CE lost: {ce_lost}/{len(ku_instances)} ({ce_lost/len(ku_instances)*100:.1f}%)")
    print(f"CE OK: {ce_ok}/{len(ku_instances)} ({ce_ok/len(ku_instances)*100:.1f}%)")
    if ce_positions:
        print(f"CE positions (for answers in pool): min={min(ce_positions)}, max={max(ce_positions)}, "
              f"avg={sum(ce_positions)/len(ce_positions):.1f}, "
              f"in top-5: {sum(1 for p in ce_positions if p <= 5)}/{len(ce_positions)}")
        # Distribution
        for threshold in [1, 3, 5, 10, 20, 30]:
            count = sum(1 for p in ce_positions if p <= threshold)
            print(f"  CE rank <= {threshold:2d}: {count}/{len(ce_positions)} ({count/len(ce_positions)*100:.1f}%)")

    # Show sample KU questions with CE positions
    print(f"\n=== Sample KU Questions ===")
    for inst_idx, inst in ku_instances[:10]:
        q = inst.get("question", "")
        answer = inst.get("answer", "")
        answer_sids = inst.get("answer_session_ids", [])
        ce_results = ce_by_inst.get(inst_idx, [])

        for cr in ce_results:
            bm25_best = cr.get("bm25_best", -1)
            ce_best = cr.get("ce_best", -1)
            stage = cr["stage"]

            # Find answer session messages
            haystack_sids = inst.get("haystack_session_ids", [])
            haystack_sessions = inst.get("haystack_sessions", [])
            ans_msgs = []
            for sid in answer_sids:
                if sid in haystack_sids:
                    si = haystack_sids.index(sid)
                    sess = haystack_sessions[si]
                    for m in sess:
                        ans_msgs.append(m.get("content", str(m))[:120])

            print(f"\n[{inst_idx}] {q[:150]}")
            print(f"  Answer: {answer[:200]}")
            print(f"  BM25 best rank: {bm25_best}, CE best rank: {ce_best}, Stage: {stage}")
            if ans_msgs:
                print(f"  Answer session msgs ({len(ans_msgs)}):")
                for mi, m in enumerate(ans_msgs[:3]):
                    print(f"    [{mi}] {m[:150]}")

    # Key insight: for KU, the answer messages often contain BOTH old and new values
    # The LLM needs to distinguish which is the current value
    print(f"\n=== KU Answer Message Pattern Analysis ===")
    entity_change_count = 0
    for inst_idx, inst in ku_instances:
        answer = inst.get("answer", "").lower()
        # Check for change indicators in answer
        change_words = ["changed", "updated", "now", "no longer", "switched", "new", "used to",
                       "recently", "instead", "rather than", "previously"]
        has_change = any(w in answer for w in change_words)
        if has_change:
            entity_change_count += 1

    print(f"Answers containing change indicators: {entity_change_count}/{len(ku_instances)}")

    # Check: how many answer sessions have messages that mention the same entity
    # with BOTH old and new values (confusing for LLM)
    confusing = 0
    for inst_idx, inst in ku_instances:
        answer_sids = inst.get("answer_session_ids", [])
        haystack_sids = inst.get("haystack_session_ids", [])
        haystack_sessions = inst.get("haystack_sessions", [])
        for sid in answer_sids:
            if sid in haystack_sids:
                si = haystack_sids.index(sid)
                sess = haystack_sessions[si]
                contents = [m.get("content", "") if isinstance(m, dict) else str(m) for m in sess]
                # Check if same entity appears multiple times with potentially different values
                # Simple heuristic: check for repeated key nouns
                import re
                all_text = " ".join(contents)
                nouns = set(re.findall(r'\b[A-Z][a-z]{3,}\b', all_text))
                for noun in nouns:
                    count = all_text.count(noun)
                    if count >= 3:
                        confusing += 1
                        break
                break
    print(f"Answer sessions with repeated entity mentions: {confusing}/{len(ku_instances)}")


if __name__ == "__main__":
    main()
