import json, sys, asyncio
sys.path.insert(0, '.')
from benchmarks.common.loader import create_benchmark_manager
from benchmarks.longmemeval_s.run import _parse_date, _find_relevant_ids, _get_time_window

async def main():
    with open('data/longmemeval_s_cleaned.json', encoding='utf-8') as f:
        data = json.load(f)
    prefs = [d for d in data if d['question_type'] == 'single-session-preference']
    
    hits_at5 = 0
    total = 0
    for inst_idx, inst in enumerate(prefs):
        mgr = create_benchmark_manager()
        sessions = inst['haystack_sessions']
        session_ids = inst['haystack_session_ids']
        haystack_dates = inst.get('haystack_dates', [])
        
        memory_id_map = {}
        turn_idx = 0
        for si, session in enumerate(sessions):
            sid = session_ids[si] if si < len(session_ids) else f"inst{inst_idx}_s{si}"
            date_str = haystack_dates[si] if si < len(haystack_dates) else None
            event_time = _parse_date(date_str) if date_str else None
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
                mid = await mgr.store(
                    content=content, types=["episodic"],
                    session_id=sid,
                    source=msg.get("role", "user") if isinstance(msg, dict) else "user",
                    event_time=event_time,
                )
                memory_id_map[turn_idx] = mid
                turn_idx += 1
        
        q = inst
        question_text = q.get('question', '')
        ans_sids = q.get('answer_session_ids', [])
        
        relevant_ids = _find_relevant_ids(q, memory_id_map, sessions, session_ids, ans_sids)
        time_window = _get_time_window(q.get('question_date', ''), q.get('question_type', ''), haystack_dates)
        
        results = await mgr.recall(query=question_text, limit=10, time_range=time_window)
        retrieved = [r.memory_id for r in results]
        
        hit = any(rid in relevant_ids for rid in retrieved[:5])
        hits_at5 += int(hit)
        total += 1
        
        # Check: is answer session in top results?
        ans_in_top = False
        for pos, r in enumerate(results):
            if r.session_id in ans_sids:
                if pos < 5:
                    ans_in_top = True
                break
        
        if not hit and total <= 5:
            print(f'Q: {question_text[:80]}')
            print(f'  Ans sess: {ans_sids}')
            print(f'  Ans in top-10: {ans_in_top}')
            print(f'  Top 5 sessions: {[r.session_id for r in results[:5]]}')
            
            # Check if answer session even appears
            found_at = -1
            for i, r in enumerate(results):
                if r.session_id in ans_sids:
                    found_at = i
                    break
            print(f'  First ans sess at pos: {found_at}')
            print()
        
        await mgr.close()
    
    print(f'R@5: {hits_at5}/{total} = {hits_at5/total*100:.1f}%')

asyncio.run(main())
