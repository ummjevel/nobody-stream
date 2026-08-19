"""Silero VAD 기반 speech start/end 검출 (Phase 2).

Silero는 고정 창 크기로만 동작한다 (16kHz에서 512 샘플 = 32ms).
파이프라인의 AudioChunk는 임의 크기(보통 100ms)로 들어오므로 내부에서
버퍼링해 창 단위로 잘라 넣는다.

VADIterator는 상태를 들고 있으므로 stream() 호출마다 새로 만든다
(세션 간 상태 오염 방지).

heavy dependency(silero-vad, torch)는 생성자에서 lazy import — `pip install -e ".[vad]"`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import numpy as np

from nobody_stream.core.interfaces import VAD
from nobody_stream.core.types import AudioChunk, VADEvent, VADEventType

# Silero가 허용하는 창 크기 (샘플 수)
_WINDOW_SIZE = {16_000: 512, 8_000: 256}


def frame_windows(buffer: bytearray, window_bytes: int) -> Iterator[bytes]:
    """buffer를 window_bytes 단위로 잘라 내보낸다. 나머지는 buffer에 남는다."""
    while len(buffer) >= window_bytes:
        window = bytes(buffer[:window_bytes])
        del buffer[:window_bytes]
        yield window


class SileroVAD(VAD):
    def __init__(
        self,
        threshold: float = 0.5,
        sampling_rate: int = 16_000,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 30,
    ) -> None:
        from silero_vad import load_silero_vad

        if sampling_rate not in _WINDOW_SIZE:
            raise ValueError(f"silero supports 8k/16k only, got {sampling_rate}")

        self.model = load_silero_vad()
        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms
        self.window_size = _WINDOW_SIZE[sampling_rate]

    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[VADEvent]:
        import torch
        from silero_vad import VADIterator

        iterator = VADIterator(
            self.model,
            threshold=self.threshold,
            sampling_rate=self.sampling_rate,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms,
        )
        window_bytes = self.window_size * 2  # s16le
        buffer = bytearray()

        try:
            async for chunk in audio:
                if chunk.sample_rate != self.sampling_rate or chunk.channels != 1:
                    raise ValueError(
                        f"expected {self.sampling_rate}Hz mono s16le, "
                        f"got {chunk.sample_rate}Hz {chunk.channels}ch"
                    )
                buffer.extend(chunk.data)
                for window in frame_windows(buffer, window_bytes):
                    samples = np.frombuffer(window, dtype=np.int16).astype(np.float32) / 32768.0
                    # 창당 512 샘플이라 추론이 sub-ms 수준 — 스레드로 넘기지 않는다
                    result = iterator(torch.from_numpy(samples))
                    if not result:
                        continue
                    if "start" in result:
                        yield VADEvent(type=VADEventType.SPEECH_START)
                    elif "end" in result:
                        yield VADEvent(type=VADEventType.SPEECH_END)
        finally:
            iterator.reset_states()
