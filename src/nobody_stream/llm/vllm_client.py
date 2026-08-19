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
        seed: int | None = None,
        enable_thinking: bool = False,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # 벤치마크에서는 temperature=0 + seed 고정이 필수다. 샘플링이 열려 있으면
        # 매 실행마다 응답 길이와 문장 구성이 달라지는데, TTS는 문장 단위로 합성하므로
        # 첫 문장 길이가 그대로 tts_ttfa가 되고 전체 길이가 동시성 부하를 정한다.
        # 그러면 파이프라인 성능이 아니라 그날 LLM이 뭘 뱉었는지를 재게 된다.
        self.seed = seed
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
            **({"seed": self.seed} if self.seed is not None else {}),
            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
        )
        async for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is not None and delta.content:
                yield TokenEvent(text=delta.content)
