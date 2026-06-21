"""Embedding E2E 测试 — 真实调用硅基流动 API。

运行时需提供 --api-key（或 --embedding-api-key）：

  pytest tests/test_embedding_e2e.py \\
    --api-key=sk-xxx \\
    --embedding-api-base-url=https://api.siliconflow.cn/v1 \\
    --embedding-api-model=BAAI/bge-large-zh-v1.5
"""
import pytest

from memoria.config import EmbeddingConfig
from memoria.embedding.openai_provider import OpenAIEmbeddingProvider


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key') and not config.getoption('--embedding-api-key')")
async def test_siliconflow_embed_single_text(e2e_embedding_api_key, e2e_embedding_api_base_url, e2e_embedding_api_model):
    """单文本嵌入：返回 1 个非零向量，维度匹配模型。"""
    cfg = EmbeddingConfig(
        provider="openai",
        model=e2e_embedding_api_model,
        api_key=e2e_embedding_api_key,
        base_url=e2e_embedding_api_base_url,
    )
    provider = OpenAIEmbeddingProvider(cfg)
    assert provider.dimension == 0  # 未显式声明维度

    results = await provider.embed(["你好，这是一个测试"])
    assert len(results) == 1
    vec = results[0]
    assert len(vec) > 0
    assert any(v != 0.0 for v in vec), "向量不应全为零"


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key') and not config.getoption('--embedding-api-key')")
async def test_siliconflow_embed_batch(e2e_embedding_api_key, e2e_embedding_api_base_url, e2e_embedding_api_model):
    """批量嵌入：返回等量向量，不同文本向量不同。"""
    cfg = EmbeddingConfig(
        provider="openai",
        model=e2e_embedding_api_model,
        api_key=e2e_embedding_api_key,
        base_url=e2e_embedding_api_base_url,
    )
    provider = OpenAIEmbeddingProvider(cfg)

    texts = ["人工智能", "机器学习", "今天天气真好"]
    results = await provider.embed(texts)
    assert len(results) == 3
    for vec in results:
        assert len(vec) > 0

    # 不同文本的向量应明显不同
    cos_sim_12 = sum(a * b for a, b in zip(results[0], results[1]))
    cos_sim_13 = sum(a * b for a, b in zip(results[0], results[2]))
    # "人工智能" vs "机器学习" 相似度应高于 "人工智能" vs "今天天气真好"
    assert cos_sim_12 > cos_sim_13, (
        f"语义相似度不符合预期: sim(AI, ML)={cos_sim_12:.3f}, sim(AI, weather)={cos_sim_13:.3f}"
    )


@pytest.mark.asyncio
@pytest.mark.skipif("not config.getoption('--api-key') and not config.getoption('--embedding-api-key')")
async def test_siliconflow_embed_with_dimension(e2e_embedding_api_key, e2e_embedding_api_base_url, e2e_embedding_api_model):
    """声明 dimension 后 provider.dimension 返回声明值。"""
    cfg = EmbeddingConfig(
        provider="openai",
        model=e2e_embedding_api_model,
        api_key=e2e_embedding_api_key,
        base_url=e2e_embedding_api_base_url,
        dimension=1024,
    )
    provider = OpenAIEmbeddingProvider(cfg)
    assert provider.dimension == 1024

    results = await provider.embed(["test"])
    assert len(results) == 1
    assert len(results[0]) == 1024
