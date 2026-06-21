import json
import os
import re

from memoria.config import LLMConfig
from memoria.llm.base import AbstractLLMProvider


class OpenAICompatibleLLMProvider(AbstractLLMProvider):
    """OpenAI 兼容的 LLM 提供者。

    支持任何兼容 OpenAI Chat Completions API 的服务：
    OpenAI / DeepSeek / 硅基流动 / Ollama / vLLM / Groq 等。

    API Key 从 config、MEMORIA_LLM_API_KEY 或 OPENAI_API_KEY 获取。
    不依赖 OpenAI 特有的 response_format — JSON 通过 prompt 指令 + 文本解析提取。
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        api_key = (
            config.api_key
            or os.getenv("MEMORIA_LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
        )
        self._model = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens

    async def generate(self, prompt: str, **kwargs) -> str:
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", self._temperature),
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
        )
        return resp.choices[0].message.content or ""

    async def generate_json(self, prompt: str, **kwargs) -> dict:
        """通过 prompt 指令 + 文本解析获取 JSON。

        在 prompt 末尾追加 JSON 输出要求，从响应中提取第一个 {...} 块。
        兼容所有 OpenAI 兼容 API，不依赖 response_format 参数。
        """
        json_prompt = (
            f"{prompt}\n\n"
            f"Return ONLY valid JSON. No markdown, no explanation, no code fences."
        )
        text = await self.generate(json_prompt, **kwargs)
        return self._extract_json(text)

    @staticmethod
    def _extract_json(text: str) -> dict:
        """从文本中提取第一个完整 JSON 对象，fallback 时包容非严格 JSON。"""
        # Try strict parse of the whole text first
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # Find first { ... } block (supports nested braces)
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Fallback: return raw text as summary
        return {"summary": text.strip()[:500]}
