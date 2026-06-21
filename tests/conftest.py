import pytest
import tempfile
import os


def pytest_addoption(parser):
    parser.addoption("--api-key", default=None, help="LLM API key for E2E tests (e.g. DeepSeek)")
    parser.addoption("--api-base-url", default=None, help="LLM API base URL (e.g. https://api.deepseek.com/v1)")
    parser.addoption("--api-model", default=None, help="LLM model name (e.g. deepseek-chat)")
    parser.addoption("--embedding-api-key", default=None, help="Embedding API key for E2E tests (e.g. SiliconFlow)")
    parser.addoption("--embedding-api-base-url", default=None, help="Embedding API base URL (e.g. https://api.siliconflow.cn/v1)")
    parser.addoption("--embedding-api-model", default=None, help="Embedding model name (e.g. BAAI/bge-large-zh-v1.5)")


@pytest.fixture(scope="session")
def e2e_api_key(request):
    return request.config.getoption("--api-key")


@pytest.fixture(scope="session")
def e2e_api_base_url(request):
    return request.config.getoption("--api-base-url") or "https://api.deepseek.com/v1"


@pytest.fixture(scope="session")
def e2e_api_model(request):
    return request.config.getoption("--api-model") or "deepseek-chat"


@pytest.fixture(scope="session")
def has_e2e_api(e2e_api_key):
    return bool(e2e_api_key)


@pytest.fixture(scope="session")
def e2e_embedding_api_key(request):
    return request.config.getoption("--embedding-api-key") or request.config.getoption("--api-key")


@pytest.fixture(scope="session")
def e2e_embedding_api_base_url(request):
    return request.config.getoption("--embedding-api-base-url") or "https://api.siliconflow.cn/v1"


@pytest.fixture(scope="session")
def e2e_embedding_api_model(request):
    return request.config.getoption("--embedding-api-model") or "BAAI/bge-large-zh-v1.5"


@pytest.fixture(scope="session")
def has_e2e_embedding_api(e2e_embedding_api_key):
    return bool(e2e_embedding_api_key)


from memoria.config import DictStoreConfig, FileStoreConfig, MemoriaConfig


@pytest.fixture
def dict_store_config():
    return DictStoreConfig(max_items=200, ttl_seconds=3600)


@pytest.fixture
def dict_only_config():
    """MemoriaConfig that uses only DictStore (no MySQL dependency)."""
    return MemoriaConfig(
        stores={
            "working": DictStoreConfig(max_items=200),
            "short_term": DictStoreConfig(max_items=200),
        },
        indexes={
            "working": ["keyword"],
            "short_term": ["keyword"],
        },
        policies={},
    )


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def file_store_config(temp_dir):
    return FileStoreConfig(base_dir=temp_dir)
