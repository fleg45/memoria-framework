import math
import re
from collections import defaultdict
from typing import Any

import jieba

from memoria.config import KeywordIndexConfig
from memoria.index.base import AbstractMemoryIndex
from memoria.record import MemoryRecord


class KeywordIndex(AbstractMemoryIndex):
    """基于倒排索引 + BM25 排序的关键词检索引擎。

    中文使用 jieba 分词 + 字符级 bigram 保底，
    英文使用空格分词 + 标点剥离 + Porter 词干提取 + 停用词过滤。
    """

    _ENGLISH_STOP_WORDS: set[str] = {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "through", "during",
        "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "may",
        "might", "shall", "can", "need", "dare", "ought", "used",
        "this", "that", "these", "those", "i", "me", "my", "we", "our", "you",
        "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
        "their", "what", "which", "who", "whom", "when", "where", "how",
        "all", "each", "every", "both", "few", "more", "most", "other", "some",
        "such", "no", "not", "only", "same", "so", "than", "too", "very",
        "just", "because", "as", "if", "then", "else", "when", "here", "there",
    }

    def __init__(self, config: KeywordIndexConfig | None = None):
        self.config = config or KeywordIndexConfig()
        self._inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
        """inverted_index[term] = {memory_id: term_frequency}"""

        self._doc_lengths: dict[str, int] = {}
        """doc_lengths[memory_id] = 本文档的总词条数"""

        self._records: dict[str, dict] = {}
        """memory_id → 索引时字段快照，用于过滤"""

        self._total_docs: int = 0
        self._avg_doc_length: float = 0.0

    async def index(self, record: MemoryRecord) -> None:
        """将记忆的内容/摘要/标签分词后加入倒排索引。

        先移除旧索引再重新建立，支持更新场景。
        """
        self._remove(record.memory_id)
        text = self._extract_text(record)
        tokens = self._tokenize(text)
        if not tokens:
            return
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, freq in tf.items():
            self._inverted_index[token][record.memory_id] = freq
        self._doc_lengths[record.memory_id] = len(tokens)
        self._records[record.memory_id] = {
            "layer": record.layer,
            "types": record.types,
            "lifecycle": record.lifecycle,
            "session_id": record.session_id,
            "owner_id": record.owner_id,
            "tags": record.tags,
        }
        self._total_docs = len(self._doc_lengths)
        if self._total_docs > 0:
            self._avg_doc_length = sum(self._doc_lengths.values()) / self._total_docs

    async def deindex(self, memory_id: str) -> None:
        """从索引中移除指定记忆的所有词条。"""
        self._remove(memory_id)

    def _remove(self, memory_id: str) -> None:
        """内部同步方法：从倒排索引、文档长度表和记录快照中移除。"""
        for term_dict in self._inverted_index.values():
            term_dict.pop(memory_id, None)
        self._doc_lengths.pop(memory_id, None)
        self._records.pop(memory_id, None)
        self._total_docs = len(self._doc_lengths)
        if self._total_docs > 0:
            self._avg_doc_length = sum(self._doc_lengths.values()) / self._total_docs
        else:
            self._avg_doc_length = 0.0
        empty_terms = [t for t, d in self._inverted_index.items() if not d]
        for t in empty_terms:
            del self._inverted_index[t]

    async def search(
        self,
        query: Any,
        filters: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[tuple[str, float]]:
        """BM25 关键词检索。

        对查询分词后，在倒排索引中计算每个匹配文档的 BM25 得分，
        用 IDF × TF 加权求和，最后按得分降序返回。

        Args:
            query: 查询字符串。
            filters: 可选字段过滤（layer / lifecycle / session_id 等）。
            limit: 返回结果数上限。
            offset: 跳过前 N 条结果。

        Returns:
            [(memory_id, bm25_score), ...]
        """
        query_text = self._to_str(query)
        query_tokens = self._tokenize(query_text)
        if not query_tokens:
            return []
        scores: dict[str, float] = {}
        k1 = self.config.bm25_k1
        b = self.config.bm25_b
        N = self._total_docs or 1
        avgdl = self._avg_doc_length or 1.0
        for token in set(query_tokens):
            postings = self._inverted_index.get(token, {})
            df = len(postings)
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            qtf = query_tokens.count(token)
            for doc_id, tf in postings.items():
                dl = self._doc_lengths.get(doc_id, 0)
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * dl / avgdl)
                score = idf * qtf * numerator / denominator
                scores[doc_id] = scores.get(doc_id, 0) + score
        if filters:
            scores = {
                mid: s for mid, s in scores.items()
                if self._match_filters(mid, filters)
            }
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[offset : offset + limit]

    async def clear(self) -> None:
        """清空全部索引数据。"""
        self._inverted_index.clear()
        self._doc_lengths.clear()
        self._records.clear()
        self._total_docs = 0
        self._avg_doc_length = 0.0

    # ── 内部方法 ──

    @staticmethod
    def _to_str(value: Any) -> str:
        """将任意值转为字符串：str 直接返回，dict/list 用 JSON 序列化。"""
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            import json
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _extract_text(self, record: MemoryRecord) -> str:
        """从记忆记录中提取可索引文本：content + summary + tags。"""
        parts = []
        if record.content is not None:
            parts.append(self._to_str(record.content))
        if record.summary:
            parts.append(record.summary)
        if record.tags:
            parts.append(" ".join(record.tags))
        return " ".join(parts)

    _VOWELS = set("aeiou")

    def _tokenize(self, text: str) -> list[str]:
        """对文本分词。

        中文 → jieba cut_for_search + 字符 bigram 保底；
        英文 → 标点剥离 + 停用词过滤 + Porter 词干提取。
        """
        if re.search(r'[一-鿿]', text):
            return self._tokenize_chinese(text)
        return self._tokenize_english(text)

    def _tokenize_chinese(self, text: str) -> list[str]:
        tokens = [w.lower() for w in jieba.cut_for_search(text) if w.strip()]
        chars = re.sub(r'\s+', '', text)
        for i in range(len(chars) - 1):
            bigram = chars[i:i + 2].lower()
            if any('一' <= c <= '鿿' for c in bigram):
                tokens.append(bigram)
        return tokens

    def _tokenize_english(self, text: str) -> list[str]:
        tokens: list[str] = []
        for w in text.split():
            w = w.strip(".,!?;:\"'()[]{}…—–-+/|\\@#$%^&*=_~`")
            w = w.lower()
            if not w or len(w) <= 1:
                continue
            if w in self._ENGLISH_STOP_WORDS:
                continue
            w = self._porter_stem(w)
            if w:
                tokens.append(w)
        return tokens

    @staticmethod
    def _porter_stem(word: str) -> str:
        """Porter stemming algorithm (1980).

        Reduces English words to their root form for better keyword matching.
        e.g. "graduated" → "graduat", "cleaning" → "clean", "running" → "run"
        """
        if len(word) <= 2:
            return word

        vowels = KeywordIndex._VOWELS

        def m_count(w: str) -> int:
            """Measure: count of VC (vowel-consonant) sequences."""
            if len(w) < 2:
                return 0
            pattern = []
            for ch in w:
                pattern.append('v' if ch in vowels else 'c')
            s = ''.join(pattern)
            s = re.sub(r'v+', 'V', s)
            s = re.sub(r'c+', 'C', s)
            return s.count('VC')

        def has_vowel(w: str) -> bool:
            return bool(re.search(r'[aeiou]', w))

        def ends_double_consonant(w: str) -> bool:
            return len(w) >= 2 and w[-1] == w[-2] and w[-1] not in vowels

        def ends_cvc(w: str) -> bool:
            if len(w) < 3:
                return False
            return (w[-3] not in vowels and w[-2] in vowels
                    and w[-1] not in vowels and w[-1] not in 'wxy')

        def replace_suffix(w: str, old: str, new: str, condition: bool = True) -> str | None:
            if condition and w.endswith(old):
                return w[:-len(old)] + new
            return None

        w = word

        # Step 1a: plurals and past participles
        if w.endswith('sses'):
            w = w[:-2]  # caresses → caress
        elif w.endswith('ies'):
            w = w[:-2]  # ponies → poni
        elif w.endswith('ss'):
            pass  # caress → caress
        elif w.endswith('s') and len(w) > 2:
            w = w[:-1]  # cats → cat

        # Step 1b: -ed and -ing
        did_step1b = False
        if w.endswith('eed'):
            stem = w[:-3]
            if m_count(stem) > 0:
                w = stem + 'ee'
        elif w.endswith('ed'):
            stem = w[:-2]
            if has_vowel(stem):
                w = stem
                did_step1b = True
        elif w.endswith('ing'):
            stem = w[:-3]
            if has_vowel(stem):
                w = stem
                did_step1b = True

        if did_step1b and w:
            if w.endswith('at') or w.endswith('bl') or w.endswith('iz'):
                w += 'e'
            elif ends_double_consonant(w) and w[-1] not in 'lsz':
                w = w[:-1]
            elif m_count(w) == 1 and ends_cvc(w):
                w += 'e'

        # Step 1c: -y → -i
        if w.endswith('y') and len(w) > 2 and has_vowel(w[:-1]):
            w = w[:-1] + 'i'

        # Step 2: derivational suffixes
        m = m_count(w)
        if m > 0:
            for old, new in [
                ('ational', 'ate'), ('tional', 'tion'), ('enci', 'ence'),
                ('anci', 'ance'), ('izer', 'ize'), ('abli', 'able'),
                ('alli', 'al'), ('entli', 'ent'), ('eli', 'e'),
                ('ousli', 'ous'), ('ization', 'ize'), ('ation', 'ate'),
                ('ator', 'ate'), ('alism', 'al'), ('iveness', 'ive'),
                ('fulness', 'ful'), ('ousness', 'ous'), ('aliti', 'al'),
                ('iviti', 'ive'), ('biliti', 'ble'),
            ]:
                result = replace_suffix(w, old, new, w.endswith(old))
                if result is not None:
                    w = result
                    break

        # Step 3: more derivational suffixes
        m = m_count(w)
        if m > 0:
            for old, new in [
                ('icate', 'ic'), ('ative', ''), ('alize', 'al'),
                ('iciti', 'ic'), ('ical', 'ic'), ('ful', ''),
                ('ness', ''),
            ]:
                result = replace_suffix(w, old, new, w.endswith(old))
                if result is not None:
                    w = result
                    break

        # Step 4: -ance/-ence/-er/-ic/-able/-ible/-ant/-ement/-ment/-ent
        m = m_count(w)
        if m > 1:
            for suffix in ['ance', 'ence', 'able', 'ible', 'ment', 'ant',
                           'ent', 'ism', 'ate', 'iti', 'ous', 'ive', 'ize']:
                if w.endswith(suffix):
                    stem = w[:-len(suffix)]
                    if m_count(stem) > 0:
                        w = stem
                        break
            else:
                if w.endswith('er') or w.endswith('ic'):
                    stem = w[:-2]
                    if m_count(stem) > 0:
                        w = stem
                elif w.endswith('al'):
                    stem = w[:-2]
                    if m_count(stem) > 0:
                        w = stem

        # Step 5a: final -e
        m = m_count(w)
        if w.endswith('e'):
            if m > 1:
                w = w[:-1]
            elif m == 1 and not ends_cvc(w[:-1]):
                w = w[:-1]

        # Step 5b: double consonant → single
        if m > 1 and ends_double_consonant(w) and w.endswith('l'):
            w = w[:-1]

        return w

    def _match_filters(self, memory_id: str, filters: dict) -> bool:
        """检查索引快照中的记录是否匹配过滤条件。"""
        record = self._records.get(memory_id)
        if record is None:
            return False
        for key, value in filters.items():
            actual = record.get(key)
            if isinstance(value, list):
                if actual not in value and not any(
                    v in (actual if isinstance(actual, list) else [])
                    for v in value
                ):
                    if not isinstance(actual, list) or not set(value) & set(actual):
                        return False
            elif actual != value:
                return False
        return True
