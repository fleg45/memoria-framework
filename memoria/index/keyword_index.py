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
    英文使用空格分词并统一小写，实现大小写无关匹配。
    """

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

    def _tokenize(self, text: str) -> list[str]:
        """对文本分词。

        包含中文 → jieba cut_for_search + 字符 bigram 保底；
        纯英文 → 空格分词 + 小写。
        """
        if re.search(r'[一-鿿]', text):
            tokens = [w.lower() for w in jieba.cut_for_search(text) if w.strip()]
            chars = re.sub(r'\s+', '', text)
            for i in range(len(chars) - 1):
                bigram = chars[i:i + 2].lower()
                if any('一' <= c <= '鿿' for c in bigram):
                    tokens.append(bigram)
            return tokens
        return [w.lower() for w in text.split() if w]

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
