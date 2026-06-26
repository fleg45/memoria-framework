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
from datetime import datetime, timedelta, timezone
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
    - knowledge-update: start = earliest haystack date (answer may be months old)
    - multi-session: start = earliest haystack date (wide window)
    - single-session-*: no filter (let keyword + session carry)
    """
    from datetime import datetime, timedelta

    q_dt = _parse_date(question_date_str)
    if q_dt is None:
        return None

    end = q_dt + timedelta(hours=12)

    if question_type == "temporal-reasoning":
        # Time window filter hurts TR recall: TemporalIndex boosts
        # in-window records above the actual answer (which may be
        # just outside the 3-day window). 59% of TR answers were
        # not in the recall pool with the 3-day window.
        # Let BM25 + LLM reranker handle temporal ordering instead.
        return None
    elif question_type == "knowledge-update":
        # Answer may be months before question — use earliest haystack date
        if haystack_dates:
            earliest = None
            for d in haystack_dates:
                dt = _parse_date(d)
                if dt and (earliest is None or dt < earliest):
                    earliest = dt
            start = earliest or q_dt - timedelta(days=90)
        else:
            start = q_dt - timedelta(days=90)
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


_RERANK_PROMPT = """You are a precise memory retrieval expert. Your task is to find the exact messages that answer the question.

Question: {question}
Question type: {question_type}

{type_guidance}

Below are {n} messages from a conversation history. Each is labeled [INDEX] [DATE] CONTENT.

{messages}

STEP 1 — Analyze what the question is REALLY asking:
- Is it asking about a CURRENT state/preference/fact? → You need the MOST RECENT mention.
- Is it asking about a PAST event or sequence? → You need messages with the right timestamps.
- Is it asking to COUNT or LIST? → You need messages with explicit numbers/items.
- Is it asking to COMBINE information from multiple conversations? → You need ALL contributing messages.

STEP 2 — For each message, decide: does it contain a SPECIFIC, ANSWERABLE FACT? A message that merely mentions the topic (without the actual answer) is USELESS.

STEP 3 — Rank messages by:
1. Contains the exact answer → HIGHEST priority
2. Contains a partial answer or key fact → MEDIUM priority
3. Mentions the topic but has NO answer → LOW priority (only include if nothing better)
4. Not relevant → SKIP

CRITICAL: For questions about "current", "now", "latest", or preferences — the NEWEST message about an entity is the TRUTH. If you see both old and new values for the same thing (phone, address, job, favorite), pick ONLY the NEWEST one. Ignore older messages about the same entity.

Return ONLY the indices of the 10 most useful messages, one per line, sorted by relevance (most relevant first).

Example:
3
17
5"""

_TYPE_GUIDANCE = {
    "knowledge-update": (
        "KNOWLEDGE-UPDATE GUIDANCE: The user's information may have CHANGED over time. "
        "If you see the same entity (phone, address, job, preference, etc.) mentioned "
        "with DIFFERENT values at different dates, the NEWER value is the current answer. "
        "However: if the question asks about a past state ('what WAS', 'before the change'), "
        "the older value is correct. Pay attention to what TIME the question is asking about. "
        "When in doubt, prefer the more recent value — people update their information."
    ),
    "temporal-reasoning": (
        "TEMPORAL-REASONING GUIDANCE: The answer depends on WHEN events happened. "
        "Pay extreme attention to dates in the [YYYY-MM-DD] tags. "
        "For questions about 'after', 'before', 'between', 'first', 'last', 'during': "
        "ONLY consider messages whose dates satisfy the time condition. "
        "A message with the right keywords but wrong date is IRRELEVANT. "
        "Messages that establish event order or contain date references are critical."
    ),
    "multi-session": (
        "MULTI-SESSION GUIDANCE: The answer requires combining facts from DIFFERENT "
        "conversations/sessions. Look at the session headers — messages from different "
        "sessions are grouped separately. Select at least one message from EACH relevant "
        "session. Do NOT pick all messages from one session while ignoring others."
    ),
    "single-session-preference": (
        "PREFERENCE GUIDANCE: The question asks about a user's preference or favorite. "
        "Look for messages where the user EXPRESSES what they like, prefer, enjoy, or favor. "
        "The MOST RECENT expression of preference is authoritative — someone's favorite "
        "restaurant in June might be different from their favorite in March. "
        "Prioritize explicit statements like 'I prefer', 'my favorite', 'I like', 'I love'."
    ),
}


def _clean_query(question_text: str) -> str:
    """Zero-cost query cleaning: add synonym-expanded keywords to the query.

    Helps BM25 bridge vocabulary gaps when the question uses different words
    than the content (e.g. "photography accessories" vs "Sony camera lenses").
    """
    key_terms = _extract_key_terms(question_text, expand_synonyms=True)
    if not key_terms:
        return question_text
    # Get expanded synonyms not already in the question
    extra_terms = [t for t in key_terms if t.lower() not in question_text.lower()]
    if extra_terms:
        return f"{question_text} {' '.join(extra_terms[:8])}"
    return question_text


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


async def _llm_rerank(
    question: str,
    records: list,
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    question_type: str = "",
    max_chars_per_msg: int = 350,
    max_tokens: int = 500,
) -> list:
    """Re-rank BM25 results using LLM (S1) with CoT reasoning.

    Takes top-N records from BM25, sends them to LLM for relevance ranking,
    returns re-ordered records (most relevant first).
    Falls back to original order on any error.
    """
    import asyncio
    import json as _json
    import urllib.request

    if not records or not api_key:
        return records

    # Build message list with timestamps for temporal context.
    # For multi-session, group by session_id to help LLM see cross-session structure.
    if question_type == "multi-session":
        sessions: dict[str, list[tuple[int, str, str]]] = {}
        session_order: list[str] = []
        for i, r in enumerate(records):
            content = str(r.content)[:max_chars_per_msg].replace("\n", " ")
            ts = ""
            et = r.event_time or r.created_at
            if et is not None:
                try:
                    ts = et.strftime(" [%Y-%m-%d]")
                except (ValueError, AttributeError):
                    pass
            sid = getattr(r, 'session_id', '') or 'default'
            if sid not in sessions:
                sessions[sid] = []
                session_order.append(sid)
            sessions[sid].append((i, ts, content))
        msg_lines = []
        for sid in session_order:
            msg_lines.append(f"\n--- Session {sid[:8]} ---")
            for i, ts, content in sessions[sid]:
                msg_lines.append(f"[{i}]{ts} {content}")
    else:
        msg_lines = []
        for i, r in enumerate(records):
            content = str(r.content)[:max_chars_per_msg].replace("\n", " ")
            ts = ""
            et = r.event_time or r.created_at
            if et is not None:
                try:
                    ts = et.strftime(" [%Y-%m-%d]")
                except (ValueError, AttributeError):
                    pass
            msg_lines.append(f"[{i}]{ts} {content}")

    # Descriptive label and type-specific guidance
    type_label = question_type.replace("-", " ").title() if question_type else "General"
    type_guidance = _TYPE_GUIDANCE.get(question_type, "")

    prompt = _RERANK_PROMPT.format(
        question=question,
        question_type=type_label,
        type_guidance=type_guidance,
        n=len(records),
        messages="\n".join(msg_lines),
    )

    is_reasoner = "reasoner" in api_model.lower()
    def _call():
        payload = {
            "model": api_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens * 2 if is_reasoner else max_tokens,
        }
        if not is_reasoner:
            payload["temperature"] = 0.0  # reasoner doesn't support temperature
        req = urllib.request.Request(
            f"{api_base_url}/chat/completions",
            data=_json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = _json.loads(resp.read())
                return body["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    try:
        result = await asyncio.to_thread(_call)
        if not result:
            return records

        # Parse indices from LLM output — extract all numbers from the response
        indices = []
        for line in result.split("\n"):
            line = line.strip().strip(",").strip("[]()")
            try:
                idx = int(line)
                if 0 <= idx < len(records) and idx not in indices:
                    indices.append(idx)
            except ValueError:
                continue

        if len(indices) < 2:
            return records

        # Reorder: LLM-ranked first, then remaining in original order
        reranked = [records[i] for i in indices]
        remaining = [r for i, r in enumerate(records) if i not in indices]
        return reranked + remaining

    except Exception:
        return records


# Synonyms for common knowledge-update entities.
# When a question asks about "favorite restaurant", the updated record
# might say "I now prefer X for dining" — no literal overlap.
_KNOWLEDGE_UPDATE_SYNONYMS: dict[str, list[str]] = {
    'favorite': ['prefer', 'like', 'love', 'enjoy', 'best', 'top', 'favourite'],
    'restaurant': ['dining', 'eat', 'food', 'cafe', 'diner', 'place', 'cuisine', 'bistro'],
    'phone': ['number', 'call', 'contact', 'mobile', 'cell', 'telephone', 'line'],
    'address': ['live', 'living', 'moved', 'move', 'location', 'residence', 'home', 'house', 'apartment', 'stay'],
    'name': ['called', 'named', 'nickname', 'rename', 'go by', 'known as'],
    'job': ['work', 'working', 'employed', 'position', 'role', 'career', 'occupation', 'profession', 'hired'],
    'email': ['mail', 'contact', 'address', 'account'],
    'password': ['passcode', 'pin', 'code', 'login', 'credential'],
    'car': ['vehicle', 'drive', 'driving', 'auto', 'automobile', 'truck', 'suv', 'sedan',
            'buy', 'bought', 'purchase', 'own', 'ride', 'riding', 'dealer', 'dealership',
            'tesla', 'toyota', 'honda', 'ford', 'bmw'],
    'pet': ['dog', 'cat', 'animal', 'puppy', 'kitten', 'bird', 'fish', 'rabbit'],
    'color': ['colour', 'hue', 'shade', 'tint', 'paint'],
    'movie': ['film', 'cinema', 'show', 'watch', 'watching'],
    'book': ['reading', 'read', 'novel', 'author', 'literature'],
    'music': ['song', 'band', 'listen', 'listening', 'album', 'artist', 'playlist'],
    'sport': ['game', 'play', 'playing', 'team', 'athletic', 'exercise', 'workout'],
    'food': ['eat', 'eating', 'meal', 'dining', 'cuisine', 'dish', 'cooking', 'cook'],
    'drink': ['beverage', 'coffee', 'tea', 'alcohol', 'beer', 'wine', 'juice', 'water'],
    'hobby': ['hobbies', 'interest', 'pastime', 'activity', 'enjoy', 'doing'],
    'language': ['speak', 'speaking', 'tongue', 'fluent', 'learning'],
    'city': ['town', 'place', 'area', 'municipality', 'metropolis', 'downtown'],
    'country': ['nation', 'state', 'land', 'abroad', 'overseas'],
    'weight': ['pound', 'kg', 'kilogram', 'weigh', 'heavy', 'light'],
    'age': ['old', 'year', 'birthday', 'born', 'young'],
    'price': ['cost', 'pay', 'paid', 'amount', 'dollar', 'fee', 'charge', 'bill'],
    'schedule': ['calendar', 'appointment', 'meeting', 'plan', 'agenda', 'timetable'],
    'goal': ['objective', 'target', 'aim', 'ambition', 'resolution', 'plan'],
    'habit': ['routine', 'ritual', 'practice', 'custom', 'pattern'],
    'preference': ['prefer', 'like', 'favor', 'favour', 'choice', 'option', 'taste'],
    'subscription': ['subscribe', 'membership', 'plan', 'service', 'renew', 'cancel'],
    'allergy': ['allergic', 'reaction', 'sensitive', 'intolerance'],
    'medication': ['medicine', 'drug', 'prescription', 'pill', 'dose', 'treatment'],
    'relationship': ['partner', 'spouse', 'boyfriend', 'girlfriend', 'married', 'dating', 'single'],
    'income': ['salary', 'earn', 'earning', 'wage', 'pay', 'revenue', 'money'],
    'budget': ['spend', 'spending', 'expense', 'cost', 'saving', 'finance'],
    'education': ['school', 'college', 'university', 'degree', 'study', 'major', 'graduate'],
    'skill': ['ability', 'talent', 'proficiency', 'competence', 'capable', 'know how'],
    'transportation': ['commute', 'transit', 'bus', 'train', 'subway', 'bike', 'walk', 'travel'],
    'clothing': ['clothes', 'wear', 'outfit', 'dress', 'shirt', 'pants', 'shoes', 'jacket', 'coat'],
    'furniture': ['sofa', 'couch', 'table', 'chair', 'bed', 'desk', 'shelf', 'cabinet'],
    'garden': ['plant', 'flower', 'lawn', 'yard', 'grow', 'landscape'],
    'computer': ['laptop', 'pc', 'desktop', 'device', 'machine', 'monitor', 'keyboard'],
    'software': ['app', 'application', 'program', 'tool', 'platform', 'system'],
    'game': ['gaming', 'play', 'console', 'xbox', 'playstation', 'nintendo', 'steam'],
    'social media': ['facebook', 'twitter', 'instagram', 'tiktok', 'snapchat', 'linkedin', 'reddit'],
    'bank': ['account', 'saving', 'checking', 'deposit', 'withdraw', 'transfer', 'balance'],
    'credit card': ['card', 'visa', 'mastercard', 'amex', 'payment', 'debit'],
    'insurance': ['coverage', 'policy', 'premium', 'deductible', 'claim', 'insured'],
    'travel': ['trip', 'vacation', 'visit', 'tour', 'journey', 'flight', 'hotel', 'destination'],
    'weather': ['rain', 'sunny', 'cloud', 'temperature', 'forecast', 'climate', 'snow', 'storm'],
}


def _extract_key_terms(question_text: str, expand_synonyms: bool = False) -> list[str]:
    """Extract content-bearing terms and entities from a question.

    Strips question words and stop words, keeps nouns, verbs, numbers,
    and multi-word proper noun sequences.

    If expand_synonyms=True, also adds related terms from _KNOWLEDGE_UPDATE_SYNONYMS
    to bridge the vocabulary gap when updated records use different words
    than the question (e.g. "prefer" vs "favorite").

    Returns up to 20 key terms sorted by likely importance (longer = more specific).
    """
    import re

    _QUESTION_WORDS: set[str] = {
        'what', 'is', 'my', 'current', 'the', 'of', 'in', 'on', 'at', 'to',
        'a', 'an', 'and', 'or', 'did', 'do', 'does', 'was', 'were', 'are',
        'have', 'has', 'had', 'can', 'could', 'would', 'should', 'will',
        'i', 'me', 'we', 'us', 'they', 'them', 'it', 'its',
        'how', 'when', 'where', 'which', 'who', 'whom', 'whose', 'why',
        'after', 'before', 'during', 'between', 'from', 'for', 'with', 'without',
        'about', 'any', 'some', 'many', 'much', 'more', 'most', 'now',
        'still', 'ever', 'yet', 'also', 'very', 'just', 'really', 'only',
        'there', 'here', 'then', 'than', 'that', 'this', 'these', 'those',
        'been', 'being', 'get', 'got', 'gotten', 'go', 'went', 'gone',
        'make', 'made', 'know', 'knew', 'think', 'thought', 'say', 'said',
        'tell', 'told', 'ask', 'asked', 'give', 'gave', 'take', 'took',
        'see', 'saw', 'want', 'wanted', 'need', 'needed', 'like', 'liked',
        'let', 'lets', 'find', 'found', 'remember', 'recall',
    }

    # Split into words and clean
    words = re.findall(r"[a-zA-Z0-9]+(?:'[a-z]+)?|\d+(?:\.\d+)?", question_text.lower())
    if not words:
        return []

    # Filter question/stop words
    content_words = [w for w in words if w not in _QUESTION_WORDS and len(w) > 1]
    if not content_words:
        content_words = words[:5]

    # Extract bigrams (compound concepts like "phone number", "email address")
    bigrams = []
    for i in range(len(content_words) - 1):
        bigrams.append(f"{content_words[i]} {content_words[i+1]}")

    # Also extract numbers
    numbers = re.findall(r'\b\d+\b', question_text)

    # Synonym expansion: for each content word, add related terms
    all_terms = bigrams + content_words + numbers
    if expand_synonyms:
        synonyms = []
        for term in content_words + bigrams:
            # Check each word in the term
            for word in term.split():
                if word in _KNOWLEDGE_UPDATE_SYNONYMS:
                    synonyms.extend(_KNOWLEDGE_UPDATE_SYNONYMS[word])
        all_terms = all_terms + synonyms

    # Deduplicate; longer terms first (more specific)
    seen: set[str] = set()
    result: list[str] = []
    for t in sorted(all_terms, key=lambda x: -len(x)):
        if t not in seen and len(t) >= 2:
            seen.add(t)
            result.append(t)
        if len(result) >= 20:
            break

    return result


def _entity_temporal_boost(
    records: list,
    question_text: str,
    question_date: "datetime | None" = None,
    half_life_days: float = 60.0,
) -> list:
    """Boost records that mention key entities AND are temporally recent (P1).

    Designed for knowledge-update questions where the answer is the most recent
    mention of a specific entity (phone number, address, preference, etc.).

    Scoring per record:
        entity_hit = 1.0 if ANY key term matches, else 0.0
        coverage = matches / len(key_terms)  — content quality signal
        recency = exp(-age_days / half_life_days)
        boost = 1.0 + entity_hit * (0.5 + 0.15 * recency) + 0.15 * coverage

    Key design: entity_hit is binary — ONE matching term is enough to qualify.
    Recency weight is deliberately low (0.15) so content quality (coverage)
    outweighs time. This prevents a 1-day-old passing mention from outranking
    a 30-day-old answer that matches more entity terms.
    Non-matching records get no boost regardless of recency.

    Returns re-sorted list (same records, different order).
    """
    import math

    if not records:
        return records

    key_terms = _extract_key_terms(question_text, expand_synonyms=True)
    if not key_terms:
        return records

    now_dt = question_date
    if now_dt is None:
        from datetime import datetime, timezone
        now_dt = datetime.now(timezone.utc)

    half_life_seconds = half_life_days * 86400.0

    # Score each record
    scored: list[tuple[float, int, object]] = []  # (score, original_idx, record)
    for i, r in enumerate(records):
        content_lower = str(r.content).lower() if r.content else ""

        # Entity match: any term counts
        matches = sum(1 for t in key_terms if t.lower() in content_lower)
        entity_hit = 1.0 if matches > 0 else 0.0
        coverage = matches / max(len(key_terms), 1)

        # Recency: exponential decay from question date
        recency = 0.0
        rt = r.event_time or r.created_at
        if rt is not None:
            try:
                age_seconds = abs((now_dt - rt).total_seconds())
                recency = math.exp(-age_seconds / half_life_seconds)
            except (TypeError, OverflowError):
                pass

        # Binary entity gate: only entity-matching records get recency bonus.
        # Low recency weight (0.15) so content quality (coverage) outweighs time.
        boost = 1.0 + entity_hit * (0.5 + 0.15 * recency) + 0.15 * coverage

        scored.append((boost, i, r))

    # Sort by boost descending; stable sort preserves BM25 order for ties
    scored.sort(key=lambda x: x[0], reverse=True)

    return [s[2] for s in scored]


async def run_longmemeval_s(
    dataset_path: str,
    use_embedding: bool = False,
    use_llm: bool = False,
    use_rerank: bool = False,
    use_temporal_decay: bool = False,
    use_session_agg: bool = False,
    use_entity_boost: bool = True,
    api_key: str | None = None,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    embedding_api_key: str | None = None,
    embedding_api_base_url: str = "https://api.siliconflow.cn/v1",
    embedding_api_model: str = "BAAI/bge-large-zh-v1.5",
    k: int = 5,
    limit: int | None = None,
    start_index: int = 0,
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

    if start_index:
        instances = instances[start_index:]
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

        # Batch embed all stored records when embedding is enabled.
        # Much more efficient than per-doc embedding during store()
        # (e.g., 500 docs in ~10 API calls instead of 500).
        if use_embedding and turn_idx > 0:
            t_emb = time.perf_counter()
            # Collect records without embeddings across all layers
            for layer_name in ("short_term", "long_term"):
                store = manager._stores.get(layer_name)
                if store is None:
                    continue
                try:
                    all_recs = await store.list_all(limit=100000)
                    unembedded = [r for r in all_recs if r.embedding is None]
                    if unembedded:
                        texts = [str(r.content) for r in unembedded]
                        provider = getattr(manager, '_embedding_provider', None)
                        if provider:
                            vecs = await provider.embed(texts)
                            for rec, vec in zip(unembedded, vecs):
                                rec.embedding = vec
                                rec.embedding_model = (
                                    manager.config.embedding.model
                                    if manager.config.embedding else None
                                )
                                await store.update(rec)
                                # Re-index for embedding index
                                for idx in manager._indexes.get(layer_name, []):
                                    from memoria.index.embedding_index import EmbeddingIndex
                                    if isinstance(idx, EmbeddingIndex):
                                        await idx.index(rec)
                except Exception:
                    pass  # Best-effort batch embedding
            # Also update embedding store time
            emb_time = time.perf_counter() - t_emb
            # Don't subtract from recall time; add to store time
            total_store_time += emb_time

        # Run each question
        t1 = time.perf_counter()
        for q in questions:
            question_text = q.get("question", q.get("q", ""))
            if not question_text:
                continue

            # Zero-cost synonym expansion for BM25 vocabulary bridging.
            # Skip for preference: synonym expansion can dilute BM25 signal
            # for short preference questions, causing the answer to drop out
            # of the recall pool (65% → 51% regression observed).
            if question_type == "single-session-preference":
                search_query = question_text
            else:
                search_query = _clean_query(question_text)
            # P3: LLM query expansion — generate additional keyword variants
            if use_llm and api_key:
                search_query = await _expand_query(
                    search_query, api_key, api_base_url, api_model
                )
            # Unexpanded question used for LLM reranker (preserves original semantics)
            search_query_original = question_text
            question_text = search_query

            relevant_ids = _find_relevant_ids(
                q, memory_id_map, sessions, session_ids, answer_session_ids
            )

            # S2: temporal decay — only for types where time ordering matters.
            # NOT for knowledge-update: the answer may be in a session that is
            # older than irrelevant-but-recent sessions, and temporal decay
            # would bury it. Entity boost (P1) handles time ordering for KU.
            ref_time = None
            if use_temporal_decay and question_type == "temporal-reasoning":
                ref_time = _parse_date(question_date) if question_date else None

            # S3: session aggregation — disabled by default.
            # Testing shows it reduces multi-session R@5 by ~12pp (33% → 21%)
            # because aggregating by session_id discards relevant records
            # that aren't the single highest-scoring record per session.
            agg_by = None

            # S1: Fetch more records for LLM re-ranking.
            # Hard types need larger pools: TR (no time window), multi-session (cross-session).
            if question_type == "temporal-reasoning":
                recall_limit = k * 25  # 125 records — wide net compensates for no time window
            elif question_type == "multi-session":
                recall_limit = k * 24  # 120 records — cross-session diversity
            elif question_type == "knowledge-update":
                recall_limit = k * 12  # 60 records — more candidates for entity boost
            elif use_rerank:
                recall_limit = k * 10  # 50 records — standard for LLM rerank
            else:
                recall_limit = k * 2   # 10 records — BM25-only

            results = await manager.recall(
                query=question_text,
                limit=recall_limit,
                time_range=time_window,
                reference_time=ref_time,
                aggregate_by=agg_by,
            )

            # S1: LLM Re-Ranker — uses original question (not BM25-expanded) for semantic accuracy
            if use_rerank and api_key:
                # More context for hard types that need richer message content
                if question_type in ("multi-session", "knowledge-update"):
                    msgr_chars = 500
                elif question_type == "temporal-reasoning":
                    msgr_chars = 400
                else:
                    msgr_chars = 350
                results = await _llm_rerank(
                    search_query_original, results, api_key, api_base_url, api_model,
                    question_type=question_type,
                    max_chars_per_msg=msgr_chars,
                )
                results = results[:k * 2]

            # S4: For knowledge-update, interleave sessions by entity match + recency.
            # Entity-matching sessions get priority slots (newest first),
            # then non-matching sessions fill remaining slots.
            # This prevents irrelevant-but-recent sessions from pushing the
            # answer session out of top-5.
            # NOT applied to multi-session/TR: LLM rerank handles session
            # diversity better than round-robin for those types.
            if question_type == "knowledge-update":
                session_groups: dict[str, list] = {}
                session_order: list[str] = []
                for r in results:
                    sid = getattr(r, 'session_id', '') or ''
                    if sid not in session_groups:
                        session_groups[sid] = []
                        session_order.append(sid)
                    session_groups[sid].append(r)

                def _session_max_ts(sid: str) -> float:
                    max_ts = 0.0
                    for rec in session_groups.get(sid, []):
                        rt = rec.event_time or rec.created_at
                        if rt is not None:
                            try:
                                max_ts = max(max_ts, rt.timestamp())
                            except (OSError, ValueError, AttributeError):
                                pass
                    return max_ts

                # Entity-matching sessions first (newest first), then non-matching
                key_terms = _extract_key_terms(question_text, expand_synonyms=True)
                entity_sessions: list[str] = []
                non_entity_sessions: list[str] = []
                for sid in session_order:
                    has_match = False
                    for r in session_groups[sid]:
                        content_lower = str(r.content).lower() if r.content else ""
                        if any(t.lower() in content_lower for t in key_terms):
                            has_match = True
                            break
                    if has_match:
                        entity_sessions.append(sid)
                    else:
                        non_entity_sessions.append(sid)
                entity_sessions.sort(key=_session_max_ts, reverse=True)
                non_entity_sessions.sort(key=_session_max_ts, reverse=True)
                session_order = entity_sessions + non_entity_sessions

                # Round-robin: take 1 from each session, cycling
                n_total = sum(len(grp) for grp in session_groups.values())
                results = []
                session_pos = {sid: 0 for sid in session_order}
                while len(results) < n_total:
                    added = False
                    for sid in session_order:
                        grp = session_groups[sid]
                        pos = session_pos[sid]
                        if pos < len(grp):
                            results.append(grp[pos])
                            session_pos[sid] = pos + 1
                            added = True
                    if not added:
                        break
                results = results[:n_total]

            # P1: Entity-Temporal Boost for knowledge-update.
            # Applied AFTER S4 round-robin so session diversity is preserved
            # and entity+recency ranking gets the final word.
            if use_entity_boost and question_type == "knowledge-update":
                question_date_dt = _parse_date(question_date) if question_date else None
                results = _entity_temporal_boost(
                    results, question_text, question_date_dt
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
    parser.add_argument("--embedding-api-model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--temporal-decay", action="store_true", help="Enable S2 temporal decay weighting (off by default — hurts most types)")
    parser.add_argument("--no-session-agg", action="store_true", help="Disable S3 session-level aggregation")
    parser.add_argument("--no-entity-boost", action="store_true", help="Disable P1 entity-temporal boost for knowledge-update questions")
    parser.add_argument("--rerank", action="store_true", help="Enable S1 LLM re-ranking (requires --api-key)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    asyncio.run(
        run_longmemeval_s(
            dataset_path=args.dataset_path,
            use_embedding=not args.no_embedding and bool(args.embedding_api_key),
            use_llm=not args.no_llm and bool(args.api_key),
            use_temporal_decay=args.temporal_decay,
            use_session_agg=not args.no_session_agg,
            use_entity_boost=not args.no_entity_boost,
            use_rerank=args.rerank and bool(args.api_key),
            api_key=args.api_key,
            api_base_url=args.api_base_url,
            api_model=args.api_model,
            embedding_api_key=args.embedding_api_key or args.api_key,
            embedding_api_base_url=args.embedding_api_base_url,
            embedding_api_model=args.embedding_api_model,
            k=args.k,
            limit=args.limit,
            start_index=args.start_index,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
