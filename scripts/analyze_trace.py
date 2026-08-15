"""Analyze KU trace output to categorize misses by pipeline stage."""
import re
import sys

trace_file = sys.argv[1] if len(sys.argv) > 1 else None
if not trace_file:
    print("Usage: python analyze_trace.py <trace_output_file>")
    sys.exit(1)

with open(trace_file, encoding="utf-8") as f:
    text = f.read()

final_lines = re.findall(
    r'\[TRACE Q(\d+)\] Final pos=(-?\d+) R@5=([\d.]+)', text
)
llm_lines = re.findall(
    r'\[TRACE Q(\d+)\] CE pos=(-?\d+) -> LLM pos=(-?\d+) \(CE top5 had answer: (\w+)\)',
    text,
)

print(f"Total final trace lines: {len(final_lines)}")
print(f"Total LLM trace lines: {len(llm_lines)}")

misses = [(q, pos) for q, pos, r in final_lines if r == "0.0"]
hits = [(q, pos) for q, pos, r in final_lines if r != "0.0"]
print(f"Hits: {len(hits)}, Misses: {len(misses)}")

# Build LLM lookup
llm_lookup = {q: (ce, llm, top5) for q, ce, llm, top5 in llm_lines}

print("\n=== Miss categorization ===")
cats = {
    "recall_lost": [],
    "ce_lost": [],
    "s4_lost": [],
    "llm_lost": [],
    "unknown": [],
}

for q_idx_str, final_pos in misses:
    info = llm_lookup.get(q_idx_str)
    if info is None:
        print(f"Q{q_idx_str}: no LLM data, Final={final_pos}")
        cats["unknown"].append(q_idx_str)
        continue

    ce_pos = int(info[0])
    llm_pos = int(info[1])
    final_pos = int(final_pos)

    if ce_pos < 0:
        cat = "recall_lost"
        detail = "not in BM25/CE pool"
    elif ce_pos > 5 and llm_pos > 5:
        cat = "ce_lost"
        detail = f"CE had at {ce_pos}, LLM couldn't recover"
    elif 0 <= llm_pos <= 4 < final_pos:
        cat = "s4_lost"
        detail = f"LLM had at pos {llm_pos}, S4/P1 pushed to {final_pos}"
    elif llm_pos > 4 and final_pos > 4:
        cat = "llm_lost"
        detail = f"LLM pushed from CE{ce_pos} to {llm_pos}, S4 couldn't recover"
    else:
        cat = "unknown"
        detail = f"CE={ce_pos}, LLM={llm_pos}, Final={final_pos}"

    cats[cat].append(q_idx_str)
    print(f"Q{q_idx_str}: CE={ce_pos}, LLM={llm_pos}, Final={final_pos} -> {cat.upper()}: {detail}")

print(f"\n=== Summary ===")
for cat, questions in cats.items():
    if questions:
        print(f"{cat}: {len(questions)} misses — Q{' Q'.join(questions)}")

print(f"\nTotal misses: {sum(len(v) for v in cats.values())}")

# Pipeline analysis
recall_had = sum(1 for _, ce, _, _ in llm_lines if int(ce) >= 0)
recall_lost_count = sum(1 for _, ce, _, _ in llm_lines if int(ce) < 0)
ce_top5_count = sum(1 for _, _, _, top5 in llm_lines if top5 == "True")
llm_top5_count = sum(1 for _, _, llm_p, _ in llm_lines if 0 <= int(llm_p) <= 4)

print(f"\n=== Pipeline Stage Analysis (78 KU questions) ===")
print(f"Recall (answer in BM25): {recall_had}/78 ({recall_had/78*100:.1f}%)")
print(f"Recall lost: {recall_lost_count}/78 ({recall_lost_count/78*100:.1f}%)")
print(f"CE top-5 (answer in CE top-5): {ce_top5_count}/78 ({ce_top5_count/78*100:.1f}%)")
print(f"LLM top-5 (answer in LLM top-5): {llm_top5_count}/78 ({llm_top5_count/78*100:.1f}%)")

# S4 impact: questions where LLM had it in top-5 but final didn't
llm_top5_but_missed = [
    q for q, _, r in final_lines
    if r == "0.0" and q in llm_lookup
    and 0 <= int(llm_lookup[q][1]) <= 4
]
print(f"\nS4/P1 damage: LLM had answer in top-5 but S4/P1 pushed it out: "
      f"{len(llm_top5_but_missed)} questions")
print(f"  Q{' Q'.join(llm_top5_but_missed)}")

# S4 help: questions where LLM didn't have it in top-5 but S4/P1 brought it in
final_top5_but_llm_missed = [
    q for q, _, r in final_lines
    if r == "1.0" and q in llm_lookup
    and int(llm_lookup[q][1]) > 4
]
print(f"\nS4/P1 recovery: LLM didn't have answer in top-5 but S4/P1 brought it in: "
      f"{len(final_top5_but_llm_missed)} questions")
print(f"  Q{' Q'.join(final_top5_but_llm_missed)}")
