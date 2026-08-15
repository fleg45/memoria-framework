"""KU pipeline tracer: trace where answer gets lost in BM25→CE→LLM→S4→P1.

Runs on KU-only dataset and logs intermediate state at each pipeline stage.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Monkey-patch _llm_rerank to capture LLM output
import benchmarks.longmemeval_s.run as bench

_original_llm_rerank = bench._llm_rerank

async def _traced_llm_rerank(*args, **kwargs):
    """Wrapper that captures LLM output indices."""
    result = await _original_llm_rerank(*args, **kwargs)
    # Store the LLM's index ordering for later analysis
    if hasattr(bench, '_trace_data'):
        # result is already reordered records; we capture what we can
        bench._trace_data['llm_result_ids'] = [
            getattr(r, 'memory_id', '') for r in result
        ]
    return result

bench._llm_rerank = _traced_llm_rerank
bench._trace_data = {}

# Now run just 10 KU instances
# (simplified — we'll run manually)
print("Tracer loaded. Use: python -c '...' to run with tracing")
