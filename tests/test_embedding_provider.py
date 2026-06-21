"""Mock-based unit tests for OpenAIEmbeddingProvider and LocalEmbeddingProvider.

Imports in these providers are deferred (inside __init__), so we inject
mock modules into sys.modules before instantiation.
"""
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memoria.config import EmbeddingConfig
from memoria.embedding.base import AbstractEmbeddingProvider


# ── Helpers ──

def _inject_mock_openai():
    """Inject a mock openai package so AsyncOpenAI is available on import."""
    mock_openai = MagicMock()
    mock_async_openai = MagicMock()
    mock_openai.AsyncOpenAI = mock_async_openai
    sys.modules["openai"] = mock_openai
    return mock_async_openai


def _remove_mock_openai():
    sys.modules.pop("openai", None)


def _inject_mock_sentence_transformers():
    """Inject mock sentence_transformers and torch packages."""
    mock_st = MagicMock()
    mock_st_module = MagicMock()
    mock_st_module.SentenceTransformer = mock_st
    sys.modules["sentence_transformers"] = mock_st_module

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    sys.modules["torch"] = mock_torch
    return mock_st, mock_torch


def _remove_mock_sentence_transformers():
    sys.modules.pop("sentence_transformers", None)
    sys.modules.pop("torch", None)


# ── AbstractEmbeddingProvider ABC ──

def test_abstract_embedding_provider_cannot_instantiate():
    """AbstractEmbeddingProvider should not be directly instantiated."""
    with pytest.raises(TypeError):
        AbstractEmbeddingProvider()


# ── OpenAIEmbeddingProvider ──


def test_openai_init_requires_model():
    """OpenAIEmbeddingProvider should raise ValueError when model is empty."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    _inject_mock_openai()
    try:
        with pytest.raises(ValueError, match="EmbeddingConfig.model must be set"):
            OpenAIEmbeddingProvider(EmbeddingConfig(model=""))
    finally:
        _remove_mock_openai()


def test_openai_init_uses_config_api_key():
    """OpenAIEmbeddingProvider should use api_key and dimension from config."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    try:
        provider = OpenAIEmbeddingProvider(EmbeddingConfig(
            model="text-embedding-3-small",
            api_key="sk-my-key",
            dimension=1536,
        ))
    finally:
        _remove_mock_openai()

    assert provider.dimension == 1536
    assert provider._model == "text-embedding-3-small"


def test_openai_init_falls_back_to_env_vars():
    """OpenAIEmbeddingProvider should fall back to env vars when no config api_key."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    try:
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-env-key"}, clear=True):
            provider = OpenAIEmbeddingProvider(EmbeddingConfig(
                model="text-embedding-3-small",
                dimension=512,
            ))
    finally:
        _remove_mock_openai()

    assert provider.dimension == 512


@pytest.mark.asyncio
async def test_openai_embed_calls_client():
    """OpenAIEmbeddingProvider.embed() should call embeddings.create with correct params."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    fake_client = MagicMock()
    fake_resp = MagicMock()
    fake_resp.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    fake_client.embeddings.create = AsyncMock(return_value=fake_resp)
    mock_async_openai.return_value = fake_client

    try:
        provider = OpenAIEmbeddingProvider(EmbeddingConfig(
            model="text-embedding-3-small",
            dimension=3,
            api_key="sk-test",
            batch_size=2,
        ))
        result = await provider.embed(["hello", "world"])
    finally:
        _remove_mock_openai()

    fake_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=["hello", "world"],
    )
    assert result == [[0.1, 0.2, 0.3]]


@pytest.mark.asyncio
async def test_openai_embed_splits_batches():
    """OpenAIEmbeddingProvider.embed() should split across batches when batch_size exceeded."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    fake_client = MagicMock()
    responses = [
        MagicMock(data=[MagicMock(embedding=[0.1, 0.2]),
                        MagicMock(embedding=[0.3, 0.4])]),
        MagicMock(data=[MagicMock(embedding=[0.5, 0.6])]),
    ]
    fake_client.embeddings.create = AsyncMock(side_effect=responses)
    mock_async_openai.return_value = fake_client

    try:
        provider = OpenAIEmbeddingProvider(EmbeddingConfig(
            model="text-embedding-3-small",
            dimension=2,
            api_key="sk-test",
            batch_size=2,
        ))
        result = await provider.embed(["a", "b", "c"])
    finally:
        _remove_mock_openai()

    assert fake_client.embeddings.create.call_count == 2
    assert len(result) == 3
    assert result == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    # Verify correct batch inputs
    call_args_list = fake_client.embeddings.create.call_args_list
    assert call_args_list[0][1]["input"] == ["a", "b"]
    assert call_args_list[1][1]["input"] == ["c"]


@pytest.mark.asyncio
async def test_openai_embed_default_config():
    """OpenAIEmbeddingProvider should work with minimal config (default batch_size=100)."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    fake_client = MagicMock()
    fake_resp = MagicMock()
    fake_resp.data = [MagicMock(embedding=[0.0])]
    fake_client.embeddings.create = AsyncMock(return_value=fake_resp)
    mock_async_openai.return_value = fake_client

    try:
        provider = OpenAIEmbeddingProvider(EmbeddingConfig(
            model="text-embedding-3-small",
            dimension=1,
            api_key="sk-test",
        ))
        result = await provider.embed(["text"])
    finally:
        _remove_mock_openai()

    assert len(result) == 1
    assert provider.dimension == 1


@pytest.mark.asyncio
async def test_openai_embed_empty_list():
    """OpenAIEmbeddingProvider.embed() with empty list should return empty list."""
    from memoria.embedding.openai_provider import OpenAIEmbeddingProvider

    mock_async_openai = _inject_mock_openai()
    fake_client = MagicMock()
    mock_async_openai.return_value = fake_client

    try:
        provider = OpenAIEmbeddingProvider(EmbeddingConfig(
            model="text-embedding-3-small",
            dimension=3,
            api_key="sk-test",
        ))
        result = await provider.embed([])
    finally:
        _remove_mock_openai()

    assert result == []
    fake_client.embeddings.create.assert_not_called()


# ── LocalEmbeddingProvider ──


def test_local_init_requires_model():
    """LocalEmbeddingProvider should raise ValueError when model is empty."""
    from memoria.embedding.local_provider import LocalEmbeddingProvider

    _inject_mock_sentence_transformers()
    try:
        with pytest.raises(ValueError, match="EmbeddingConfig.model must be set"):
            LocalEmbeddingProvider(EmbeddingConfig(model=""))
    finally:
        _remove_mock_sentence_transformers()


def test_local_init_loads_sentence_transformer():
    """LocalEmbeddingProvider should load SentenceTransformer with given model."""
    from memoria.embedding.local_provider import LocalEmbeddingProvider

    mock_st, mock_torch = _inject_mock_sentence_transformers()
    try:
        LocalEmbeddingProvider(EmbeddingConfig(
            model="BAAI/bge-small-zh-v1.5",
            dimension=512,
        ))
    finally:
        _remove_mock_sentence_transformers()

    mock_st.assert_called_once_with("BAAI/bge-small-zh-v1.5", device="cpu")


def test_local_init_detects_cuda():
    """LocalEmbeddingProvider should use CUDA when available."""
    from memoria.embedding.local_provider import LocalEmbeddingProvider

    mock_st, mock_torch = _inject_mock_sentence_transformers()
    mock_torch.cuda.is_available.return_value = True
    try:
        LocalEmbeddingProvider(EmbeddingConfig(
            model="intfloat/multilingual-e5-small",
            dimension=384,
        ))
    finally:
        _remove_mock_sentence_transformers()

    mock_st.assert_called_once_with("intfloat/multilingual-e5-small", device="cuda")


@pytest.mark.asyncio
async def test_local_embed_returns_vectors():
    """LocalEmbeddingProvider.embed() should encode texts and return list of vectors."""
    from memoria.embedding.local_provider import LocalEmbeddingProvider

    mock_st, mock_torch = _inject_mock_sentence_transformers()
    fake_model = MagicMock()
    fake_model.encode.return_value = MagicMock()
    fake_model.encode.return_value.tolist.return_value = [[0.1, 0.2], [0.3, 0.4]]
    mock_st.return_value = fake_model

    try:
        provider = LocalEmbeddingProvider(EmbeddingConfig(
            model="BAAI/bge-small-zh-v1.5",
            dimension=2,
        ))
        result = await provider.embed(["hello", "world"])
    finally:
        _remove_mock_sentence_transformers()

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    fake_model.encode.assert_called_once_with(
        ["hello", "world"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def test_local_dimension_property():
    """LocalEmbeddingProvider.dimension should return configured dimension."""
    from memoria.embedding.local_provider import LocalEmbeddingProvider

    mock_st, mock_torch = _inject_mock_sentence_transformers()
    try:
        provider = LocalEmbeddingProvider(EmbeddingConfig(
            model="BAAI/bge-small-zh-v1.5",
            dimension=384,
        ))
    finally:
        _remove_mock_sentence_transformers()

    assert provider.dimension == 384
