from abc import ABC, abstractmethod


class AbstractLLMProvider(ABC):
    """LLM 提供者抽象基类。任何实现都可以被框架使用。

    用户可通过 LLMConfig 选择任意兼容的 LLM 服务
    （OpenAI / DeepSeek / 硅基流动 / Ollama / vLLM 等），
    只需实现 generate 和 generate_json 两个方法。
    """

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """生成文本响应。"""

    @abstractmethod
    async def generate_json(self, prompt: str, **kwargs) -> dict:
        """生成结构化 JSON 响应。

        各实现自行决定如何获取 JSON：
        - OpenAI 兼容 API：在 prompt 末尾追加 "Return valid JSON."
        - 原生 JSON mode：使用 provider 特有的 API 参数
        """
