from abc import ABC, abstractmethod


class AbstractEmbeddingProvider(ABC):
    """嵌入提供者抽象基类。将文本转换为稠密向量。"""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """将一批文本转换为向量列表。

        Args:
            texts: 待嵌入的文本列表。

        Returns:
            等长的向量列表，每个向量维度 = self.dimension。
        """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """输出向量维度。"""
