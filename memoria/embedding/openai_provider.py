import os

from memoria.config import EmbeddingConfig
from memoria.embedding.base import AbstractEmbeddingProvider


class OpenAIEmbeddingProvider(AbstractEmbeddingProvider):
    """OpenAI 兼容的嵌入提供者。

    支持 OpenAI / DeepSeek / 硅基流动等任何兼容 OpenAI API 的服务。
    API Key 可从 config、环境变量 OPENAI_API_KEY 或 MEMORIA_EMBEDDING_API_KEY 获取。
    """

    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or EmbeddingConfig()
        if not self.config.model:
            raise ValueError(
                "EmbeddingConfig.model must be set explicitly. "
                "Choose any model supported by your provider "
                "(e.g. 'text-embedding-3-small', 'bge-large-zh-v1.5')."
            )
        api_key = (self.config.api_key
                   or os.getenv("MEMORIA_EMBEDDING_API_KEY")
                   or os.getenv("MEMORIA_LLM_API_KEY")
                   or os.getenv("OPENAI_API_KEY"))
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=self.config.base_url,
        )
        self._dimension = self.config.dimension
        self._model = self.config.model

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        batch_size = self.config.batch_size
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = await self._client.embeddings.create(
                model=self._model,
                input=batch,
            )
            results.extend([d.embedding for d in resp.data])
        return results
