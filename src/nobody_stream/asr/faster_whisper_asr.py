"""faster-whisper 기반 chunked streaming ASR (Phase 1).

Whisper는 true-streaming 모델이 아니므로, 누적 버퍼를 일정 주기로
재전사(re-transcribe)해 partial을 만들고 스트림 종료 시 final을 낸다.
partial 주기가 짧을수록 반응성이 좋아지지만 GPU 부하가 늘어난다
(누적 길이만큼 매번 다시 돌기 때문에 비용은 O(n^2)) — Phase 1 트레이드오프.

heavy dependency(faster-whisper)는 생성자에서 lazy import — `pip install -e ".[asr]"`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np

from nobody_stream.core.interfaces import ASR
from nobody_stream.core.types import AudioChunk, TranscriptEvent

WHISPER_SAMPLE_RATE = 16_000


class FasterWhisperASR(ASR):
    def __init__(
        self,
        model: str = "large-v3-turbo",
        language: str = "ko",
        device: str = "auto",
        compute_type: str = "default",
        partial_interval_s: float = 1.0,
        beam_size: int = 1,
        num_workers: int = 1,
    ) -> None:
        """num_workers: 동시에 처리할 전사 요청 수.

        기본값 1이면 ctranslate2가 요청을 직렬화해서, 세션 N개가 붙으면
        latency도 N배가 된다 (2026-08-14 실측: 4동시 = 단일의 3.95배).
        동시 세션을 받는 서버라면 세션 수에 맞춰 올려야 한다.
        """
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model, device=device, compute_type=compute_type, num_workers=num_workers
        )
        self.language = language
        self.partial_interval_s = partial_interval_s
        self.beam_size = beam_size

    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]:
        buffer = bytearray()
        pending_s = 0.0
        async for chunk in audio:
            if chunk.sample_rate != WHISPER_SAMPLE_RATE or chunk.channels != 1:
                raise ValueError(
                    f"expected {WHISPER_SAMPLE_RATE}Hz mono s16le, "
                    f"got {chunk.sample_rate}Hz {chunk.channels}ch"
                )
            buffer.extend(chunk.data)
            pending_s += chunk.duration
            if pending_s >= self.partial_interval_s:
                pending_s = 0.0
                text = await asyncio.to_thread(self._transcribe, bytes(buffer))
                if text:
                    yield TranscriptEvent(text=text, is_final=False)

        if buffer:
            text = await asyncio.to_thread(self._transcribe, bytes(buffer))
            yield TranscriptEvent(text=text, is_final=True)

    def _transcribe(self, pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _info = self.model.transcribe(
            samples, language=self.language, beam_size=self.beam_size
        )
        return "".join(segment.text for segment in segments).strip()
