"""Cascade S2S pipeline: VAD → ASR → LLM → TTS, fully streaming.

Phase 1 골격. 각 스테이지는 async iterator로 연결되고 TurnMetrics에
타임스탬프를 기록한다. barge-in / cancel / session state는 Phase 2에서
이 파일이 아니라 serving 레이어와 함께 추가한다.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from nobody_stream.core.interfaces import ASR, LLM, TTS, VoicePipeline
from nobody_stream.core.types import AudioChunk, Message
from nobody_stream.metrics.collector import TurnMetrics


class CascadePipeline(VoicePipeline):
    def __init__(
        self,
        asr: ASR,
        llm: LLM,
        tts: TTS,
        system_prompt: str = "You are a helpful voice assistant. Keep replies short.",
    ) -> None:
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.system_prompt = system_prompt
        self.history: list[Message] = []
        self.last_turn: TurnMetrics | None = None

    async def run(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        metrics = TurnMetrics()
        self.last_turn = metrics

        # 1) ASR: 스트리밍으로 partial을 받고 final에서 턴을 확정한다.
        user_text = ""
        async for event in self.asr.stream(audio):
            if metrics.asr_first_partial is None:
                metrics.mark("asr_first_partial", event.timestamp)
            if event.is_final:
                metrics.mark("asr_final", event.timestamp)
                user_text = event.text
        if not user_text:
            return

        # 2) LLM → 3) TTS: token 스트림을 그대로 TTS에 흘려 TTFA를 최소화한다.
        self.history.append(Message(role="user", content=user_text))
        messages = [Message(role="system", content=self.system_prompt), *self.history]

        agent_text_parts: list[str] = []

        async def text_stream() -> AsyncIterator[str]:
            metrics.mark("llm_request")
            async for token in self.llm.stream(messages):
                if metrics.llm_first_token is None:
                    metrics.mark("llm_first_token", token.timestamp)
                metrics.mark("llm_last_token", token.timestamp)
                if metrics.tts_first_text is None:
                    metrics.mark("tts_first_text")
                agent_text_parts.append(token.text)
                yield token.text

        async for chunk in self.tts.stream(text_stream()):
            if metrics.tts_first_audio is None:
                metrics.mark("tts_first_audio", chunk.timestamp)
            metrics.mark("tts_last_audio", chunk.timestamp)
            metrics.audio_duration += chunk.duration
            yield chunk

        self.history.append(Message(role="assistant", content="".join(agent_text_parts)))
