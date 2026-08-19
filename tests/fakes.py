"""테스트용 fake 컴포넌트 (세션/서빙 테스트 공용).

모델 없이 파이프라인 배선과 턴 경계 동작을 결정적으로 검증하기 위한 것들.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from nobody_stream.core import ASR, LLM, TTS, AudioChunk, Message, TokenEvent, TranscriptEvent
from nobody_stream.core.interfaces import VAD
from nobody_stream.core.types import VADEvent, VADEventType
from nobody_stream.pipeline import CascadePipeline
from nobody_stream.tts.text_chunker import split_sentences

CHUNKS_PER_SENTENCE = 2
LLM_TOKENS = ["첫 ", "문장", ". ", "둘째 ", "문장", ". ", "셋째 ", "문장", "."]
FULL_TEXT = "첫 문장. 둘째 문장. 셋째 문장."
USER_TEXT = "안녕하세요"
CHUNK_BYTES = b"\x00" * 3200  # 100ms @ 16kHz s16le


def audio_chunk(sample_rate: int = 16_000) -> AudioChunk:
    return AudioChunk(data=CHUNK_BYTES, sample_rate=sample_rate)


class ScriptedVAD(VAD):
    """입력 청크 인덱스에 맞춰 발화 경계 이벤트를 낸다."""

    def __init__(self, script: dict[int, VADEventType]) -> None:
        self.script = script

    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[VADEvent]:
        index = 0
        async for _ in audio:
            if index in self.script:
                yield VADEvent(type=self.script[index])
            index += 1


class FakeASR(ASR):
    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]:
        async for _ in audio:
            pass
        yield TranscriptEvent(text=USER_TEXT, is_final=True)


class FakeLLM(LLM):
    async def stream(self, messages: list[Message]) -> AsyncIterator[TokenEvent]:
        for token in LLM_TOKENS:
            await asyncio.sleep(0)
            yield TokenEvent(text=token)


class SlowTTS(TTS):
    """문장마다 여러 청크를 천천히 내보내 barge-in이 끼어들 틈을 만든다."""

    def __init__(self, sample_rate: int = 24_000, chunk_delay_s: float = 0.02) -> None:
        self.sample_rate = sample_rate
        self.chunk_delay_s = chunk_delay_s

    async def stream(self, text: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        buffer = ""
        async for delta in text:
            buffer += delta
            sentences, buffer = split_sentences(buffer)
            for sentence in sentences:
                for _ in range(CHUNKS_PER_SENTENCE):
                    yield AudioChunk(
                        data=CHUNK_BYTES, sample_rate=self.sample_rate, text=sentence
                    )
                    await asyncio.sleep(self.chunk_delay_s)


class TrackingPipeline(CascadePipeline):
    """truncate 호출을 관측 가능하게 만든 테스트용 파이프라인."""

    def __init__(self, tts_sample_rate: int = 24_000) -> None:
        super().__init__(asr=FakeASR(), llm=FakeLLM(), tts=SlowTTS(sample_rate=tts_sample_rate))
        self.truncated = asyncio.Event()
        self.spoken: str | None = None

    def truncate(self, spoken_text: str) -> None:
        super().truncate(spoken_text)
        self.spoken = spoken_text
        self.truncated.set()
