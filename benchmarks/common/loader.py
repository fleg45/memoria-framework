"""Shared MemoriaManager bootstrapping for benchmarks.

Uses DictStore by default so benchmarks can run without MySQL.
"""

from memoria import MemoriaManager
from memoria.config import (
    DictStoreConfig,
    EmbeddingConfig,
    EmbeddingIndexConfig,
    LLMConfig,
    MemoriaConfig,
)


def create_benchmark_manager(
    use_embedding: bool = False,
    use_llm: bool = False,
    api_key: str | None = None,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    embedding_api_key: str | None = None,
    embedding_api_base_url: str = "https://api.siliconflow.cn/v1",
    embedding_api_model: str = "BAAI/bge-large-zh-v1.5",
    dict_max_items: int = 5000,
) -> MemoriaManager:
    """Create a MemoriaManager configured for benchmark reproducibility.

    Uses DictStore for all layers (no external DB dependency).
    Keyword + temporal indexes always enabled; embedding optional.
    """
    stores: dict = {
        "working": DictStoreConfig(max_items=200),
        "short_term": DictStoreConfig(max_items=dict_max_items),
        "long_term": DictStoreConfig(max_items=dict_max_items),
        "archive": DictStoreConfig(max_items=dict_max_items),
    }

    indexes: dict = {
        "working": ["keyword"],
        "short_term": ["keyword", "temporal"],
        "long_term": ["keyword", "temporal"],
        "archive": ["keyword"],
    }

    if use_embedding:
        for layer in ("short_term", "long_term"):
            if "embedding" not in indexes[layer]:
                indexes[layer].append("embedding")

    llm_cfg = None
    if use_llm and api_key:
        llm_cfg = LLMConfig(api_key=api_key, base_url=api_base_url, model=api_model)

    emb_cfg = None
    if use_embedding and embedding_api_key:
        emb_cfg = EmbeddingConfig(
            api_key=embedding_api_key,
            base_url=embedding_api_base_url,
            model=embedding_api_model,
        )

    embedding_index_config = None
    if use_embedding:
        embedding_index_config = EmbeddingIndexConfig(dimension=1024)

    config = MemoriaConfig(
        stores=stores,
        indexes=indexes,
        default_layer="short_term",
        llm=llm_cfg,
        embedding=emb_cfg,
        embedding_index=embedding_index_config,
    )

    return MemoriaManager(config)
