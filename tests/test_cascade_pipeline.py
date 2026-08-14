"""Fake 컴포넌트로 cascade 배선과 metrics 파생 계산을 검증한다."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from nobody_stream.core import ASR, LLM, TTS, AudioChunk, Message, TokenEvent, TranscriptEvent
from nobody_stream.pipeline import CascadePipeline


class FakeASR(ASR):
    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]:
        async for _ in audio:
            pass
        yield TranscriptEvent(text="안녕", is_final=False)
        yield TranscriptEvent(text="안녕하세요", is_final=True)


class FakeLLM(LLM):
    async def stream(self, messages: list[Message]) -> AsyncIterator[TokenEvent]:
        for token in ["네, ", "반갑", "습니다."]:
            await asyncio.sleep(0)
            yield TokenEvent(text=token)


class FakeTTS(TTS):
    async def stream(self, text: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        async for _ in text:
            yield AudioChunk(data=b"\x00" * 3200)  # 100ms @ 16kHz s16le mono


async def _audio_input() -> AsyncIterator[AudioChunk]:
    for _ in range(3):
        yield AudioChunk(data=b"\x00" * 3200)


async def test_cascade_streams_audio_and_records_metrics() -> None:
    pipeline = CascadePipeline(asr=FakeASR(), llm=FakeLLM(), tts=FakeTTS())
    pipeline.last_turn = None

    chunks = [chunk async for chunk in pipeline.run(_audio_input())]

    assert len(chunks) == 3
    assert pipeline.history[-1].content == "네, 반갑습니다."

    assert pipeline.last_turn is not None
    summary = pipeline.last_turn.summary()
    assert "llm_ttft" in summary
    assert "tts_ttfa" in summary
    assert pipeline.last_turn.audio_duration > 0
