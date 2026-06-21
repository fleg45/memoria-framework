import asyncio

from memoria.config import EmbeddingConfig
from memoria.embedding.base import AbstractEmbeddingProvider


class LocalEmbeddingProvider(AbstractEmbeddingProvider):
    """本地嵌入提供者，使用 sentence-transformers。

    首次加载自动下载模型，自动检测 GPU。
    通过 EmbeddingConfig 指定 model 和其他参数。
    """

    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or EmbeddingConfig()
        if not self.config.model:
            raise ValueError(
                "EmbeddingConfig.model must be set explicitly. "
                "Choose any sentence-transformers model "
                "(e.g. 'BAAI/bge-small-zh-v1.5', 'all-MiniLM-L6-v2')."
            )
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(self.config.model, device=device)
        self._dimension = self.config.dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist(),
        )
        return embeddings
