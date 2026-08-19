"""vLLM OpenAI-compatible streaming LLM client (Phase 1).

vLLM 서버는 별도 프로세스로 띄운다:

    vllm serve Qwen/Qwen3-8B --port 8000

heavy dependency(openai)는 생성자에서 lazy import — `pip install -e ".[llm]"`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

from nobody_stream.core.interfaces import LLM
from nobody_stream.core.types import Message, TokenEvent


class VLLMClient(LLM):
    """Streams chat-completion text deltas from a vLLM OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str = "EMPTY",
        max_tokens: int = 256,
        temperature: float = 0.7,
        enable_thinking: bool = False,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # 음성 파이프라인 기본은 thinking off — 켜두면 <think> 태그와 추론 내용이
        # 토큰 스트림에 섞여 TTS가 그대로 읽는다 (Qwen3 계열 vLLM 확장).
        self.enable_thinking = enable_thinking
        self.client = AsyncOpenAI(
            base_url=base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key,
        )

    async def aclose(self) -> None:
        """HTTP 커넥션 정리. 안 하면 이벤트 루프 종료 시 httpcore가 시끄럽다."""
        await self.client.close()

    async def stream(self, messages: list[Message]) -> AsyncIterator[TokenEvent]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
        )
        async for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is not None and delta.content:
                yield TokenEvent(text=delta.content)
