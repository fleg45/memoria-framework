import json, sys, asyncio
sys.path.insert(0, '.')
from benchmarks.common.loader import create_benchmark_manager
from benchmarks.longmemeval_s.run import (_parse_date, _find_relevant_ids, _get_time_window, _entity_temporal_boost)

async def main():
    with open('data/longmemeval_s_cleaned.json', encoding='utf-8') as f:
        data = json.load(f)
    ku = [d for d in data if d['question_type'] == 'knowledge-update']
    
    # Analyze failure modes
    correct_session_wrong_record = 0
    wrong_session = 0
    neither = 0
    total = 0
    
    for inst in ku[:30]:
        mgr = create_benchmark_manager()
        sessions = inst['haystack_sessions']
        session_ids = inst['haystack_session_ids']
        haystack_dates = inst.get('haystack_dates', [])
        
        memory_id_map = {}
        turn_idx = 0
        for si, session in enumerate(sessions):
            sid = session_ids[si] if si < len(session_ids) else f"inst_s{si}"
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
        q_text = q['question']
        ans_sids = q.get('answer_session_ids', [])
        q_date = q.get('question_date', '')
        
        relevant_ids = _find_relevant_ids(q, memory_id_map, sessions, session_ids, ans_sids)
        time_window = _get_time_window(q_date, q['question_type'], haystack_dates)
        
        # No temporal decay for KU
        results = await mgr.recall(query=q_text, limit=30, time_range=time_window)
        
        # S4 round-robin
        session_groups = {}
        session_order = []
        for r in results:
            sid = getattr(r, 'session_id', '') or ''
            if sid not in session_groups:
                session_groups[sid] = []
                session_order.append(sid)
            session_groups[sid].append(r)
        
        def _session_max_ts(sid):
            max_ts = 0.0
            for rec in session_groups.get(sid, []):
                rt = rec.event_time or rec.created_at
                if rt is not None:
                    try:
                        max_ts = max(max_ts, rt.timestamp())
                    except (OSError, ValueError, AttributeError):
                        pass
            return max_ts
        
        session_order.sort(key=_session_max_ts, reverse=True)
        
        s4_results = []
        session_pos = {sid: 0 for sid in session_order}
        while len(s4_results) < 30:
            added = False
            for sid in session_order:
                grp = session_groups[sid]
                pos = session_pos[sid]
                if pos < len(grp):
                    s4_results.append(grp[pos])
                    session_pos[sid] = pos + 1
                    added = True
            if not added:
                break
        s4_results = s4_results[:30]
        
        # Entity boost
        boosted = _entity_temporal_boost(s4_results, q_text, _parse_date(q_date))
        
        retrieved = [r.memory_id for r in boosted]
        hit = any(rid in relevant_ids for rid in retrieved[:5])
        
        if not hit:
            # Check: is the correct SESSION in top-5?
            correct_sids = set()
            for r in boosted[:5]:
                if r.session_id in ans_sids:
                    correct_sids.add(r.session_id)
            
            if correct_sids:
                # Correct session found, but wrong record
                correct_session_wrong_record += 1
            else:
                # Check if answer session is in results at all
                ans_in_results = False
                for r in boosted:
                    if r.session_id in ans_sids:
                        ans_in_results = True
                        break
                if ans_in_results:
                    wrong_session += 1  # Answer session exists but not in top-5
                else:
                    neither += 1  # Answer session not in top-30 at all
        
        total += 1
        await mgr.close()
    
    print(f'Analyzed {total} KU questions')
    print(f'Correct session but wrong record in top-5: {correct_session_wrong_record} ({correct_session_wrong_record/total*100:.0f}%)')
    print(f'Wrong session in top-5: {wrong_session} ({wrong_session/total*100:.0f}%)')
    print(f'Answer session not in top-30: {neither} ({neither/total*100:.0f}%)')

asyncio.run(main())
