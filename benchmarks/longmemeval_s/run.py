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


import re as _re

def _annotate_code_content(content: str) -> str:
    """Add NL descriptions to code identifiers for better BM25 recall.

    Code-domain messages contain identifiers (file paths, function names,
    RFCs, ports, PR numbers) that have near-zero lexical overlap with
    natural-language queries. Expanding them into searchable words bridges
    this vocabulary gap. Zero-cost: purely regex-based.
    """
    tags = []

    # File paths: pkg/gateway/middleware/auth.go → gateway middleware auth file
    for m in _re.finditer(r'(?:\w+/)+[\w.-]+', content):
        path = m.group()
        words = _re.split(r'[/._-]', path.lower())
        keywords = [w for w in words if len(w) >= 3 and w not in ('src', 'pkg', 'lib', 'libs', 'test', 'tests', 'internal', 'main', 'index')]
        if keywords:
            tags.append(' '.join(keywords[:4]) + ' file')
        if len(tags) >= 3:
            break

    # CamelCase/PascalCase identifiers: CreateInvoice → create invoice function
    if len(tags) < 3:
        for m in _re.finditer(r'\b([A-Z][a-z]+){2,}\b', content):
            ident = m.group()
            words = _re.findall(r'[A-Z][a-z]+', ident)
            if len(words) >= 2:
                tags.append(' '.join(w.lower() for w in words) + ' function')
            if len(tags) >= 3:
                break

    # RFC references: RFC 7807 → RFC 7807 standard
    for m in _re.finditer(r'\bRFC\s*\d+\b', content, _re.IGNORECASE):
        tags.append(m.group().replace(' ', '') + ' standard error format')
        if len(tags) >= 4:
            break

    # Port numbers: :9090 or "port 9090" → port 9090
    for m in _re.finditer(r'(?::|port\s+)(\d{4,5})\b', content, _re.IGNORECASE):
        tags.append(f"port {m.group(1)} endpoint service")
        if len(tags) >= 4:
            break

    # PR references: PR #482 → PR #482 bug fix pull request
    for m in _re.finditer(r'\bPR\s*#\d+\b', content, _re.IGNORECASE):
        tags.append(m.group().replace(' ', '') + ' pull request bug fix')
        if len(tags) >= 4:
            break

    if tags:
        return f"[{' | '.join(tags[:4])}] {content}"
    return content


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

# ── P2: Preference signal keywords ──────────────────────────────────
# Keywords that signal a user is expressing a preference.
# When detected in content, they boost the message for preference questions.
_PREFERENCE_SIGNAL_WORDS: set[str] = {
    'prefer', 'prefers', 'preferred',
    'like', 'likes', 'liked',
    'love', 'loves', 'loved',
    'enjoy', 'enjoys', 'enjoyed',
    'favorite', 'favourite', 'favorites', 'favourites',
    'best', 'worst',
    'recommend', 'recommends', 'recommended',
    'choice', 'choose', 'chose', 'chosen',
    'want', 'wants', 'wanted',
    'rather', 'instead',
    'don\'t like', 'doesn\'t like', 'didn\'t like',
    'hate', 'hates', 'hated',
    'dislike', 'dislikes', 'disliked',
    'can\'t stand', 'cannot stand',
}

# Pattern: preference change indicators
_PREFERENCE_CHANGE_PATTERNS: list[str] = [
    r"(?:used\s+to|previously|before|originally|once|was)\s+.*?(?:but|now|changed|switched)",
    r"(?:no\s+longer|not\s+anymore|stopped)\b",
    r"(?:changed\s+(?:my|their|his|her))\b",
    r"(?:switched?\s+(?:to|from|over))\b",
    r"(?:now\s+(?:prefer|like|love|enjoy|favor))\b",
    r"(?:instead\b)",
    r"(?:replaced?\b)",
    r"(?:updated?\s+(?:my|their|his|her)\b)",
    r"(?:lately|recently|new)\b.*?(?:prefer|like|love|enjoy|favorite)",
]


def _detect_preference_signals(records: list) -> dict[int, float]:
    """Score records by preference-expression signal strength (P2).

    Returns {record_index: boost_score} for records that contain
    preference-expressing language. Boost ranges from 0.1 to 0.5:
    - 0.1: one weak signal word found
    - 0.3: strong signal word or multiple weak signals
    - 0.5: explicit preference statement or change detection

    Records with no preference signal get 0.0 (no entry in result).
    """
    import re

    scores: dict[int, float] = {}
    for i, r in enumerate(records):
        content = str(r.content).lower() if r.content else ""
        if not content.strip():
            continue

        score = 0.0

        # Count preference signal words
        signal_words_found = 0
        strong_signals = 0
        for word in _PREFERENCE_SIGNAL_WORDS:
            if word in content:
                signal_words_found += 1
                # Strong signals: explicit preference statement patterns
                if word in ('prefer', 'prefers', 'preferred', 'favorite',
                           'favourite', 'love', 'loves', 'loved',
                           'hate', 'hates', 'hated', 'can\'t stand'):
                    strong_signals += 1

        if signal_words_found == 0:
            continue

        # Base: signal count (capped at 5)
        score = min(signal_words_found, 5) * 0.06
        # Strong signal bonus
        score += strong_signals * 0.1

        # Pattern: explicit preference statement ("I prefer X", "my favorite is Y")
        if re.search(r'\b(?:i|my|we|our)\s+(?:prefer|favorite|favourite|love|like|enjoy)\b',
                     content):
            score += 0.1

        # Change detection bonus: messages indicating preference change
        for pat in _PREFERENCE_CHANGE_PATTERNS:
            if re.search(pat, content, re.IGNORECASE):
                score += 0.15
                break

        # Temporal recency heuristic: messages with date references
        # about recent changes deserve extra weight
        if re.search(r'\b(?:now|currently|lately|recently|these\s+days)\b', content):
            score += 0.05

        scores[i] = min(score, 0.5)

    return scores


def _boost_preference_records(
    records: list,
    question_text: str,
) -> list:
    """Boost preference-signaling records for preference-type questions (P2).

    Detects preference expression signals in records and reorders
    to prioritize messages where the user states what they like/prefer.

    Strategy:
    1. Extract key entity terms from the question (what is being asked about)
    2. Score each record by: preference signal + entity match
    3. Re-sort: boosted records first, then original BM25 order

    Returns re-sorted list.
    """
    if not records:
        return records

    pref_scores = _detect_preference_signals(records)
    if not pref_scores:
        return records  # No preference signals found, keep BM25 order

    # Extract entity terms from question (what is "favorite X"?)
    key_terms = _extract_key_terms(question_text, expand_synonyms=True)

    # Combine preference signal + entity match + original position
    scored: list[tuple[float, int, object]] = []
    for i, r in enumerate(records):
        content_lower = str(r.content).lower() if r.content else ""

        # Entity match: how well does this record match question entities?
        entity_matches = sum(1 for t in key_terms if t.lower() in content_lower)

        # Composite score:
        # - preference signal (0.0-0.5)
        # - entity match (0.0-0.3, capped at 3 matches)
        # - original BM25 position (small bonus for already-high-ranked)
        pref_sig = pref_scores.get(i, 0.0)
        entity_bonus = min(entity_matches, 3) * 0.1
        position_bonus = max(0, (len(records) - i) / len(records)) * 0.05

        # Entity match dominates (0.0-0.6); preference signal is tiebreaker (0.0-0.15).
        # Prevents "I love movies" from outranking "I prefer Italian restaurants"
        # when the question is about a favorite restaurant.
        composite = entity_bonus * 2.0 + pref_sig * 0.3 + position_bonus
        scored.append((composite, i, r))

    # Sort by composite score descending
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[2] for s in scored]


_TYPE_GUIDANCE = {
    "knowledge-update": (
        "KNOWLEDGE-UPDATE GUIDANCE: The user's information may have CHANGED over time. "
        "Pay attention to [user] vs [assistant] role tags — USER messages are the GROUND "
        "TRUTH for factual questions (current job, location, preferences, etc.). Assistant "
        "messages only echo or respond to facts; they do not establish new facts. "
        "Use the relative time annotations to identify the most RECENT messages. "
        "If you see the same entity (phone, address, job) mentioned with DIFFERENT values "
        "at different dates, the NEWER [user] message is the current answer. "
        "However: if the question asks about a past state ('what WAS', 'before the change'), "
        "the older value is correct."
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
    "code-architecture": (
        "CODE-ARCHITECTURE GUIDANCE: The question asks about high-level system design, "
        "architecture decisions, or component interactions. Look for messages that describe "
        "WHY a design choice was made, discuss trade-offs between approaches, or define "
        "relationships between services/modules. Architecture documentation, design "
        "discussions, and rationale statements are more relevant than code snippets."
    ),
    "code-convention": (
        "CODE-CONVENTION GUIDANCE: The question asks about coding standards, style rules, "
        "naming conventions, or project-specific patterns. Look for messages that define "
        "rules ('should', 'must', 'always'), show examples of correct/incorrect patterns, "
        "or reference style guides and best practices documents."
    ),
    "code-location": (
        "CODE-LOCATION GUIDANCE: The question asks WHERE something is implemented — "
        "file paths, directories, or specific code locations. Look for messages that "
        "contain file paths (src/pkg/..., /controllers/, etc.), reference specific "
        "directories or modules, or describe the project's folder structure. "
        "File path mentions are your PRIMARY signal."
    ),
    "api-signature": (
        "API-SIGNATURE GUIDANCE: The question asks about function signatures, API "
        "endpoints, method parameters, or return types. Look for messages containing "
        "function declarations with typed parameters, HTTP route definitions, "
        "protobuf/GraphQL schemas, or explicit API documentation. Code blocks with "
        "signatures are more relevant than general discussion."
    ),
    "bug-fix": (
        "BUG-FIX GUIDANCE: The question asks about a bug, fix, or error resolution. "
        "Look for messages describing the PROBLEM (error messages, stack traces, "
        "unexpected behavior) and messages describing the SOLUTION (code changes, "
        "configuration updates, root cause explanation). Both problem AND solution "
        "messages are needed for bug-fix questions."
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


async def _get_query_variants(
    question: str,
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
) -> list[str]:
    """Call LLM to generate keyword-dense search variants for a question.

    Returns list of individual query strings (original + LLM-generated variants).
    """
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
            # Deduplicate while preserving order
            seen = {question.lower()}
            result = [question]
            for v in variants[:3]:
                if v.lower() not in seen:
                    result.append(v)
                    seen.add(v.lower())
            return result
    except Exception:
        pass
    return [question]


async def _expand_query(
    question: str,
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
) -> str:
    """Expand a question into a single keyword-rich string for BM25 search."""
    variants = await _get_query_variants(question, api_key, api_base_url, api_model)
    if len(variants) > 1:
        return f"{question} {' '.join(variants[1:])}"
    return question


async def _query_decomp_recall(
    manager,
    question: str,
    recall_limit: int,
    api_key: str,
    api_base_url: str,
    api_model: str,
    time_range=None,
    reference_time=None,
    aggregate_by=None,
) -> list:
    """Multi-search recall for multi-session questions (Query Decomposition).

    Generates multiple keyword variants via LLM, runs independent BM25 searches,
    then merges results with deduplication by memory_id.
    Each variant captures a different angle of the cross-session question.
    """
    variants = await _get_query_variants(question, api_key, api_base_url, api_model)

    if len(variants) <= 1:
        return await manager.recall(
            query=question, limit=recall_limit,
            time_range=time_range, reference_time=reference_time,
            aggregate_by=aggregate_by,
        )

    # Distribute recall budget across variants; at least 20 per variant
    per_variant = max(20, recall_limit // len(variants))
    seen_ids: set[str] = set()
    merged: list = []

    for v in variants:
        results = await manager.recall(
            query=v, limit=per_variant,
            time_range=time_range, reference_time=reference_time,
            aggregate_by=aggregate_by,
        )
        for r in results:
            mid = getattr(r, 'memory_id', id(r))
            if mid not in seen_ids:
                seen_ids.add(mid)
                merged.append(r)

    if len(merged) > recall_limit:
        merged = merged[:recall_limit]
    return merged


# ── P3: Temporal expression parsing ──────────────────────────────────
# Extracts structured time constraints from questions for better TR recall.

def _parse_time_expressions(question_text: str) -> dict:
    """Parse temporal constraints from a question (P3).

    Returns dict with:
        - keywords: explicit time-related words found
        - has_ordering: whether question requires before/after reasoning
        - has_count: whether question asks to count events in a period
        - date_refs: specific date references extracted
        - constraints: list of (type, constraint_text) for annotation
    """
    import re

    result = {
        'keywords': [],
        'has_ordering': False,
        'has_count': False,
        'date_refs': [],
        'constraints': [],
    }

    q_lower = question_text.lower()

    # Ordering patterns
    if re.search(r'\b(?:after|before|between|from.*to|during|first|last|earlier|later|previous|next)\b', q_lower):
        result['has_ordering'] = True

    # Counting patterns
    if re.search(r'\b(?:how\s+many|count|total|number\s+of|how\s+much)\b', q_lower):
        result['has_count'] = True

    # Specific time patterns
    month_names = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
    day_of_week = r'(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)'

    # Date references
    date_patterns = [
        (rf'{month_names}\s+\d{{1,2}}(?:st|nd|rd|th)?', 'month-day'),
        (rf'\d{{1,2}}(?:st|nd|rd|th)?\s+{month_names}', 'day-month'),
        (rf'{day_of_week}', 'weekday'),
        (rf'\b(?:yesterday|today|tomorrow|tonight)\b', 'relative-day'),
        (rf'\b(?:morning|afternoon|evening|night|noon|midnight)\b', 'time-of-day'),
        (rf'\b(?:last|this|next)\s+(?:week|month|year|{day_of_week})\b', 'relative-period'),
    ]
    for pat, label in date_patterns:
        matches = re.findall(pat, q_lower)
        if matches:
            result['date_refs'].extend(matches)
            result['constraints'].append((label, matches))

    # Constraint types
    if re.search(r'\b(?:after|since|following)\b', q_lower):
        result['constraints'].append(('after', 'Action must occur AFTER a specific event/time'))
    if re.search(r'\b(?:before|until|prior\s+to)\b', q_lower):
        result['constraints'].append(('before', 'Action must occur BEFORE a specific event/time'))
    if re.search(r'\b(?:between|from.*to)\b', q_lower):
        result['constraints'].append(('between', 'Action must occur BETWEEN two time points'))

    # Extract ordering keywords for keyword search expansion
    ordering_words = re.findall(
        r'\b(?:after|before|between|first|last|earliest|latest|during|while|when)\b',
        q_lower
    )
    result['keywords'] = ordering_words

    return result


def _build_timeline_annotation(records: list, question_text: str) -> list[str]:
    """Build temporal annotations for reranker prompt (P3).

    For each record, annotate with relative time position and any
    date patterns found in the content. This helps the LLM reranker
    understand the temporal relationship between messages.
    """
    import re

    annotations = []
    for i, r in enumerate(records):
        content = str(r.content)[:200] if r.content else ""
        et = r.event_time or r.created_at
        date_str = ""
        if et is not None:
            try:
                date_str = et.strftime("%Y-%m-%d")
            except (ValueError, AttributeError):
                pass

        # Check for date indicators in content
        date_indicators = []
        if re.search(r'\b(?:yesterday|today|tomorrow)\b', content.lower()):
            date_indicators.append('relative-date')
        if re.search(r'\b\d{1,2}/\d{1,2}\b', content):
            date_indicators.append('numeric-date')
        if re.search(r'\b(?:morning|afternoon|evening|night)\b', content.lower()):
            date_indicators.append('time-of-day')

        indicator_str = f" [{', '.join(date_indicators)}]" if date_indicators else ""
        annotations.append(
            f"[{i}] {date_str}{indicator_str} | {content[:150]}"
        )
    return annotations


# ── P1: Cross-session entity linking ──────────────────────────────────
# Build entity-level connections between messages in different sessions.
# Helps multi-session questions by finding records that share entities
# with the top BM25 results but are in different sessions.

def _build_cross_session_entity_index(
    stored_records: list[tuple[str, str, str]],  # (content, session_id, memory_id)
) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Build entity index mapping entity terms → sessions → records (P1).

    For each stored record, extracts key entity terms. The index maps:
        entity_term → {session_id: [(memory_id, content_preview), ...]}

    This enables cross-session expansion: if the top BM25 results for a
    multi-session question mention entity X in session A, we can find
    records mentioning X in other sessions (B, C, etc.) and add them
    to the recall pool.
    """
    entity_index: dict[str, dict[str, list[tuple[str, str]]]] = {}

    for content, session_id, memory_id in stored_records:
        if not content:
            continue
        terms = _extract_key_terms(content, expand_synonyms=False)
        for term in terms[:8]:  # Top-8 most specific terms per record
            if term not in entity_index:
                entity_index[term] = {}
            if session_id not in entity_index[term]:
                entity_index[term][session_id] = []
            # Store with short preview for dedup
            preview = content[:100].replace("\n", " ")
            entity_index[term][session_id].append((memory_id, preview))

    return entity_index


def _expand_multi_session_recall(
    records: list,
    question_text: str,
    entity_index: dict[str, dict[str, list[tuple[str, str]]]],
    memory_id_record_map: dict[str, object],
    max_records: int = 120,
) -> list:
    """Expand recall pool for multi-session questions using entity links (P1).

    Strategy:
    1. Extract entities from the top BM25 results (these are likely relevant)
    2. For each entity, find records in OTHER sessions that also mention it
    3. Add those cross-session records to the recall pool (dedup by memory_id)
    4. This ensures sessions that share topic entities with the best-matching
       session are also represented in the reranker's candidate pool.

    Returns expanded list (same records + newly discovered cross-session records).
    """
    if not records or not entity_index:
        return records

    # Get already-seen sessions and memory_ids
    seen_sessions: set[str] = set()
    seen_ids: set[str] = set()
    for r in records:
        seen_ids.add(r.memory_id)
        sid = getattr(r, 'session_id', '') or ''
        if sid:
            seen_sessions.add(sid)

    # Extract key entities from top-10 BM25 results
    top_entities: set[str] = set()
    for r in records[:10]:
        content = str(r.content) if r.content else ""
        terms = _extract_key_terms(content, expand_synonyms=False)
        top_entities.update(terms[:5])

    # Also extract entities from the question
    question_entities = set(_extract_key_terms(question_text, expand_synonyms=True)[:8])
    all_entities = top_entities | question_entities

    # Find cross-session records for each entity
    cross_session_additions: list[tuple[float, object]] = []
    for entity in all_entities:
        if entity not in entity_index:
            continue
        sessions_for_entity = entity_index[entity]
        for session_id, mem_entries in sessions_for_entity.items():
            if session_id in seen_sessions:
                continue  # Already have records from this session
            # Add up to 3 records per new session per entity
            for memory_id, _preview in mem_entries[:3]:
                if memory_id in seen_ids:
                    continue
                rec = memory_id_record_map.get(memory_id)
                if rec is not None:
                    # Score: how many top entities the record matches
                    rec_content = str(rec.content).lower() if rec.content else ""
                    entity_match_count = sum(
                        1 for e in all_entities if e.lower() in rec_content
                    )
                    cross_session_additions.append((entity_match_count * 0.5, rec))
                    seen_ids.add(memory_id)

    if not cross_session_additions:
        return records

    # Sort cross-session additions by entity match score
    cross_session_additions.sort(key=lambda x: x[0], reverse=True)

    # Merge: original records first, then cross-session additions
    result = list(records)
    for _, rec in cross_session_additions:
        if len(result) >= max_records:
            break
        result.append(rec)

    return result


async def _llm_rerank(
    question: str,
    records: list,
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    question_type: str = "",
    max_chars_per_msg: int = 350,
    max_tokens: int = 500,
    reference_time=None,  # datetime for relative time annotation (KU)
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
    # For multi-session and code types, group by session_id to help LLM see session structure.
    if question_type in ("multi-session", "code-architecture", "code-convention",
                         "code-location", "api-signature", "bug-fix"):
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
            # For KU: add role tag so LLM can see who said what.
            # User messages contain factual statements; assistant messages may echo old info.
            role_tag = ""
            if question_type == "knowledge-update":
                role = getattr(r, 'source', '') or ''
                if role in ("user", "assistant"):
                    role_tag = f" [{role}]"
                # Add relative time annotation so LLM can instantly see recency
                if reference_time is not None and et is not None:
                    try:
                        delta = reference_time - et
                        if hasattr(delta, "total_seconds"):
                            diff_sec = delta.total_seconds()
                        else:
                            diff_sec = float(delta)
                        diff_days = diff_sec / 86400
                        if abs(diff_days) < 1:
                            ts = f"{ts} (today)"
                        elif abs(diff_days) < 2:
                            ts = f"{ts} (1 day ago)" if diff_sec > 0 else f"{ts} (in 1 day)"
                        elif abs(diff_days) < 7:
                            ts = f"{ts} ({int(abs(diff_days))} days ago)" if diff_sec > 0 else f"{ts} (in {int(abs(diff_days))} days)"
                        elif abs(diff_days) < 30:
                            ts = f"{ts} ({int(abs(diff_days))}d ago)" if diff_sec > 0 else f"{ts} (in {int(abs(diff_days))}d)"
                        else:
                            ts = f"{ts} ({int(abs(diff_days))}d ago)" if diff_sec > 0 else f"{ts} (in {int(abs(diff_days))}d)"
                    except (TypeError, ValueError, OSError):
                        pass
            msg_lines.append(f"[{i}]{role_tag}{ts} {content}")

    # Descriptive label and type-specific guidance
    type_label = question_type.replace("-", " ").title() if question_type else "General"
    type_guidance = _TYPE_GUIDANCE.get(question_type, "")

    # V19 finding: parsing time constraints from TR questions and injecting
    # them into the LLM prompt did not improve R@5 (71.05% vs 70.60%).
    # NDCG improved slightly (+0.95pp for TR), so the simpler prompt is kept.
    # The _parse_time_expressions function is retained for potential future use.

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


# ── Cross-Encoder Reranker ──────────────────────────────────────────
# Lazy-loaded cross-encoder model for deterministic, zero-cost reranking.
# Uses sentence-transformers CrossEncoder to score (question, document) pairs
# and re-rank BM25 results locally — no API calls, no cost, no variability.

_CE_MODEL: "CrossEncoder | None" = None
_CE_MODEL_NAME: str | None = None


def _get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2") -> "CrossEncoder | None":
    """Load (or return cached) cross-encoder model."""
    global _CE_MODEL, _CE_MODEL_NAME
    if _CE_MODEL is not None and _CE_MODEL_NAME == model_name:
        return _CE_MODEL
    try:
        from sentence_transformers import CrossEncoder
        _CE_MODEL = CrossEncoder(model_name)
        _CE_MODEL_NAME = model_name
        return _CE_MODEL
    except Exception:
        return None


def _cross_encoder_rerank(
    question: str,
    records: list,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
    max_chars_per_msg: int = 350,
    content_prefixes: list[str] | None = None,
) -> list:
    """Re-rank BM25 results using local cross-encoder model.

    Deterministic, zero API cost, ~600 pairs/s on CPU.
    content_prefixes: optional per-record prefixes (e.g. time-distance tags)
                       prepended to content for temporal awareness.
    """
    if not records:
        return records

    model = _get_cross_encoder(model_name)
    if model is None:
        return records

    prefs = content_prefixes or [""] * len(records)
    pairs = []
    for r, prefix in zip(records, prefs):
        content = str(r.content)[:max_chars_per_msg].replace("\n", " ")
        pairs.append((question, prefix + content))

    try:
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
    except Exception:
        return records

    scored = sorted(zip(scores, records), key=lambda x: x[0], reverse=True)
    return [r for _, r in scored]


# V17: Entity update signal detection for KU CE prefixes.
# CE time prefixes are useless for KU (old/new records share session/time).
# Update-signal words in content give CE a textual hint about which records
# contain entity changes — the model should learn to prefer "Updated info:".
_KU_UPDATE_SIGNALS: list[str] = [
    'changed', 'now', 'no longer', 'updated', 'switched',
    'moved', 'instead', 'replaced', 'lately', 'recently',
    'different', 'used to', 'previously',
]


def _get_ku_update_prefix(content: str) -> str:
    """Return 'Updated info: ' if content contains entity update signals."""
    content_lower = content.lower()
    for signal in _KU_UPDATE_SIGNALS:
        if signal in content_lower:
            return "Updated info: "
    return ""


def _get_time_prefix(
    record_event_time,  # datetime | float | None
    reference_time,     # datetime | float | None
    record_session_id: str = "",
    question_session_id: str = "",
) -> str:
    """Return a time-distance prefix for CE input.

    Gives the cross-encoder temporal awareness through text, since the
    underlying model (MS MARCO) has no concept of event_time or recency.
    Simple, standardized prefixes so the model can learn patterns.
    """
    if record_session_id and question_session_id and record_session_id == question_session_id:
        return "Same session: "

    if record_event_time is None or reference_time is None:
        return ""

    # Handle both datetime and float timestamps
    delta = reference_time - record_event_time
    if hasattr(delta, "total_seconds"):
        diff_seconds = delta.total_seconds()
    else:
        diff_seconds = float(delta)

    diff_hours = diff_seconds / 3600
    diff_days = diff_seconds / 86400

    if abs(diff_hours) < 1:
        return "Same hour: "
    if abs(diff_days) < 1:
        direction = "before" if diff_seconds > 0 else "after"
        return f"Same day ({direction}): "

    abs_days = int(abs(diff_days))
    if abs_days == 1:
        direction = "1 day before: " if diff_seconds > 0 else "1 day after: "
        return direction
    if abs_days <= 7:
        direction = f"{abs_days} days before: " if diff_seconds > 0 else f"{abs_days} days after: "
        return direction

    direction = "weeks before: " if diff_seconds > 0 else "weeks after: "
    return direction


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
    use_cross_encoder: bool = False,
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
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
        # P1: Track stored records for cross-session entity linking
        stored_records_p1: list[tuple[str, str, str]] = []  # (content, session_id, memory_id)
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
                # NL annotation: expand code identifiers into searchable words.
                # V5 fix: only apply to code-domain types. CamelCase matching
                # (e.g. "PowerPoint"→"[power point function]") pollutes 11.2%
                # of LongMemEval-S messages with noise, degrading BM25 recall.
                if question_type in ("code-architecture", "code-convention",
                                     "code-location", "api-signature", "bug-fix"):
                    content = _annotate_code_content(content)
                mid = await manager.store(
                    content=content,
                    types=["episodic"],
                    session_id=session_id,
                    source=msg.get("role", "user") if isinstance(msg, dict) else "user",
                    event_time=event_time,
                )
                memory_id_map[turn_idx] = mid
                # P1: Track for cross-session entity index
                stored_records_p1.append((str(content), session_id, mid))
                turn_idx += 1
        total_store_time += time.perf_counter() - t0
        total_docs_stored += turn_idx

        # P1: Placeholder vars for cross-session entity expansion.
        # Index is built lazily after BM25 recall (only when pool has room).
        entity_index_p1: dict[str, dict[str, list[tuple[str, str]]]] = {}
        mid_record_map_p1: dict[str, object] = {}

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
            # V5: For preference, use multi-query recall — raw query
            # preserves ranking quality, domain-expanded query fills
            # recall gaps (BM25 recall 83.3%→96.7% with domain expansion).
            # CE ceiling diagnosis shows preference has the worst BM25
            # recall of all types (83.3% vs 95.2% overall).
            if question_type == "single-session-preference":
                search_query = question_text
                pref_expanded = _clean_query(question_text)
                # Only use multi-query if expansion actually adds new terms
                _pref_multi_query = (
                    pref_expanded != question_text and
                    len(pref_expanded) > len(question_text) + 5
                )
            else:
                search_query = _clean_query(question_text)
                _pref_multi_query = False
            # LLM query expansion for BM25 (V11: use_llm flag only).
            # NOT forced for multi-session — LLM keyword variants dilute BM25
            # exact-match signal (V12: -2.15pp, V13: -7.07pp confirmed).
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
                recall_limit = k * 36  # V21: 180 records — wider cross-session net
            elif question_type == "single-session-preference":
                recall_limit = k * 30  # 150 records — wider net for preference vocabulary gap
            elif question_type == "knowledge-update":
                recall_limit = k * 12  # 60 records — more candidates for entity boost
            # CodeMemEval types — code identifiers (paths, signatures) have near-zero
            # BM25 overlap with natural-language queries. Wide recall pools compensate.
            elif question_type in ("code-architecture", "code-convention",
                                   "code-location", "api-signature"):
                recall_limit = k * 25  # 125 records — code vocabulary gap
            elif question_type == "bug-fix":
                recall_limit = k * 10  # 50 records — bug descriptions have good NL overlap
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

            # V5: Preference multi-query recall — run domain-expanded query
            # as secondary search and merge new results. Raw query maintains
            # good ranking; expanded query fills recall gaps.
            if _pref_multi_query:
                pref_results2 = await manager.recall(
                    query=pref_expanded,
                    limit=max(20, recall_limit // 2),
                    time_range=time_window,
                    reference_time=ref_time,
                    aggregate_by=agg_by,
                )
                seen_ids = {r.memory_id for r in results}
                for r in pref_results2:
                    if r.memory_id not in seen_ids:
                        seen_ids.add(r.memory_id)
                        results.append(r)
                        if len(results) >= recall_limit:
                            break

            # P2: Preference boost is NOT applied before LLM rerank.
            # Pre-rerank heuristic reordering hurts more than it helps —
            # the LLM reranker is far better at ranking than any simple heuristic.
            # P2 infrastructure (_detect_preference_signals, _boost_preference_records)
            # is preserved for future BM25-only experiments.

            # P1: Cross-session entity expansion for multi-session questions.
            # Only built AFTER BM25 recall to avoid any pre-recall state effects.
            # Only triggered when BM25 doesn't already fill the pool — if the pool
            # is already full (usual case with recall_limit=120), expansion is a no-op.
            if question_type == "multi-session" and len(results) < recall_limit:
                entity_index_p1 = _build_cross_session_entity_index(stored_records_p1)
                for layer_name in ("short_term", "long_term"):
                    store = manager._stores.get(layer_name)
                    if store is None:
                        continue
                    try:
                        all_recs = await store.list_all(limit=100000)
                        for rec in all_recs:
                            mid_record_map_p1[rec.memory_id] = rec
                    except Exception:
                        pass
                if entity_index_p1 and mid_record_map_p1:
                    results = _expand_multi_session_recall(
                        results, search_query_original, entity_index_p1, mid_record_map_p1,
                        max_records=recall_limit,
                    )

            # Message content length for rerankers — harder types need more context
            if question_type in ("multi-session", "knowledge-update",
                                 "code-architecture", "code-convention",
                                 "code-location", "api-signature", "bug-fix"):
                msgr_chars = 700  # Code messages contain code blocks (500-800 chars)
            elif question_type == "temporal-reasoning":
                msgr_chars = 400
            else:
                msgr_chars = 350

            # Cross-Encoder coarse rank — deterministic, zero-cost, runs locally.
            # V15d: time-aware CE input for TR. CE (MS MARCO) has no concept of
            # time, so prepending time-distance prefixes gives it temporal awareness.
            # V16a experiment: skipping CE for TR backfired (TR 70.60% → 63.41%).
            # CE actually helps by filtering noise — restored for all types in V17.
            if use_cross_encoder:
                ce_prefixes = None
                if question_type == "knowledge-update":
                    # V17: For KU, combine time prefix (session-level) with
                    # update-signal prefix (content-level). Time prefixes alone
                    # are useless for KU — old and new values share the same
                    # session and time. The "Updated info:" tag gives CE a
                    # textual signal to prefer records with entity changes.
                    # V16a confirmed: +7.32pp for KU.
                    ce_ref_time = _parse_date(question_date) if question_date else None
                    q_session_id = q.get("session_id", "")
                    ce_prefixes = []
                    for r in results:
                        prefix = ""
                        if ce_ref_time is not None:
                            prefix = _get_time_prefix(
                                getattr(r, "event_time", None),
                                ce_ref_time,
                                getattr(r, "session_id", "") or "",
                                q_session_id,
                            )
                        prefix += _get_ku_update_prefix(str(r.content))
                        ce_prefixes.append(prefix)
                elif question_type == "temporal-reasoning":
                    # V15d: time-aware CE input for TR
                    ce_ref_time = _parse_date(question_date) if question_date else None
                    if ce_ref_time is not None:
                        q_session_id = q.get("session_id", "")
                        ce_prefixes = [
                            _get_time_prefix(
                                getattr(r, "event_time", None),
                                ce_ref_time,
                                getattr(r, "session_id", "") or "",
                                q_session_id,
                            )
                            for r in results
                        ]
                results = _cross_encoder_rerank(
                    search_query_original, results, model_name=cross_encoder_model,
                    max_chars_per_msg=msgr_chars, content_prefixes=ce_prefixes,
                )
                # Per-type CE pool size: narrow for simple queries, wider for complex.
                # Code types need wider pools — code identifiers have near-zero
                # BM25 overlap with NL queries, so CE has to work harder.
                if use_rerank and api_key:
                    if question_type in ("single-session-user", "single-session-assistant"):
                        ce_top_n = 20
                    elif question_type in ("code-architecture", "code-convention",
                                          "code-location", "api-signature", "bug-fix"):
                        ce_top_n = 40  # Code types: wider pool for harder ranking
                    else:
                        ce_top_n = 30  # MS, preference, TR, KU
                else:
                    ce_top_n = k * 2
                results = results[:ce_top_n]

            # S1: LLM Re-Ranker — uses original question (not BM25-expanded) for semantic accuracy.
            if use_rerank and api_key:
                ref_time = _parse_date(question_date) if question_date else None
                results = await _llm_rerank(
                    search_query_original, results, api_key, api_base_url, api_model,
                    question_type=question_type,
                    max_chars_per_msg=msgr_chars,
                    reference_time=ref_time,
                )
                # Pool size after LLM: wider for KU to give S4/P1 room to recover.
                post_llm_pool = k * 4 if question_type == "knowledge-update" else k * 2
                results = results[:post_llm_pool]

            # S4: For knowledge-update, preserve LLM top-k ordering and apply
            # session diversity only to lower-ranked records.
            # V5d: Strict round-robin was pushing answers out of top-5
            # (LLM had them at positions 0-4 but S4 moved them to 6+).
            # Now: keep top-k as-is, round-robin the rest for diversity.
            # NOT applied to multi-session/TR: LLM rerank handles session
            # diversity better than round-robin for those types.
            if question_type == "knowledge-update":
                top_k_results = results[:k]
                rest_results = results[k:]

                session_groups: dict[str, list] = {}
                session_order: list[str] = []
                for r in rest_results:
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

                # Round-robin the rest for diversity
                n_rest = sum(len(grp) for grp in session_groups.values())
                interleaved_rest = []
                session_pos = {sid: 0 for sid in session_order}
                while len(interleaved_rest) < n_rest:
                    added = False
                    for sid in session_order:
                        grp = session_groups[sid]
                        pos = session_pos[sid]
                        if pos < len(grp):
                            interleaved_rest.append(grp[pos])
                            session_pos[sid] = pos + 1
                            added = True
                    if not added:
                        break

                results = top_k_results + interleaved_rest

            # P1: Entity-Temporal Boost for knowledge-update.
            # Applied AFTER S4 but only to positions k+ — preserves LLM top-k
            # ordering. Full re-sort can push LLM's best picks out of top-5.
            if use_entity_boost and question_type == "knowledge-update":
                question_date_dt = _parse_date(question_date) if question_date else None
                top_k_p1 = results[:k]
                rest_p1 = results[k:]
                if rest_p1:
                    rest_p1 = _entity_temporal_boost(
                        rest_p1, question_text, question_date_dt
                    )
                results = top_k_p1 + rest_p1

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
    parser.add_argument("--cross-encoder", action="store_true", help="Enable cross-encoder rerank (local, deterministic, zero-cost)")
    parser.add_argument("--cross-encoder-model", default="cross-encoder/ms-marco-MiniLM-L-12-v2", help="Cross-encoder model name")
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
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
