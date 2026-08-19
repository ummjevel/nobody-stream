"""faster-whisper 기반 chunked streaming ASR (Phase 1).

Whisper는 true-streaming 모델이 아니므로 스트리밍 정책이 필요하다. 두 가지를
`policy` 플래그 하나로 A/B 할 수 있게 같은 클래스 안에 둔다.

- `greedy` (기본): 누적 버퍼를 일정 주기로 통째로 재전사해 partial을 만들고,
  스트림 종료 시 전체를 한 번 더 돌려 final을 낸다. 구현은 단순하지만
  누적 길이만큼 매번 다시 도는 O(n^2)이고, 이미 말한 단어가 partial마다
  바뀔 수 있다.
- `local_agreement`: LocalAgreement-2 (ufal/whisper_streaming, MIT). 연속된 두
  가설의 공통 접두사만 확정하고 확정 지점까지 오디오 버퍼를 잘라낸다.
  partial이 뒤집히지 않고 중복 디코딩이 줄어든다. 로직은
  `nobody_stream.asr.local_agreement` 에 모델과 분리해 두었다.

heavy dependency(faster-whisper)는 생성자에서 lazy import — `pip install -e ".[asr]"`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any, Literal, get_args

import numpy as np

from nobody_stream.asr.compute_stats import ASRComputeStats
from nobody_stream.asr.local_agreement import Hypothesis, LocalAgreementStream, TimedWord
from nobody_stream.core.interfaces import ASR
from nobody_stream.core.types import AudioChunk, TranscriptEvent

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16_000

StreamingPolicy = Literal["greedy", "local_agreement"]
POLICIES: tuple[str, ...] = get_args(StreamingPolicy)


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
        policy: str = "greedy",
        buffer_trimming_s: float = 15.0,
    ) -> None:
        """num_workers: 동시에 처리할 전사 요청 수.

        기본값 1이면 ctranslate2가 요청을 직렬화해서, 세션 N개가 붙으면
        latency도 N배가 된다 (2026-08-14 실측: 4동시 = 단일의 3.95배).
        동시 세션을 받는 서버라면 세션 수에 맞춰 올려야 한다.

        policy: `greedy`(기본, 기존 동작) 또는 `local_agreement`.
        buffer_trimming_s: local_agreement 전용. 버퍼가 이 길이를 넘으면 확정
            지점 이전의 세그먼트 경계에서 오디오를 잘라낸다. 낮출수록 연산량은
            줄지만 whisper가 보는 문맥이 짧아져 CER이 나빠질 수 있다.
        """
        # 모델을 올리기 전에 검증한다 — 오타 하나 때문에 수십 초 로딩을 기다릴 이유가 없다.
        if policy not in POLICIES:
            raise ValueError(f"unknown asr policy: {policy!r} (expected one of {POLICIES})")

        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model, device=device, compute_type=compute_type, num_workers=num_workers
        )
        self.language = language
        self.partial_interval_s = partial_interval_s
        self.beam_size = beam_size
        self.policy = policy
        self.buffer_trimming_s = buffer_trimming_s
        # 마지막 발화의 ASR 연산량. 헌장 D 후보의 대체 채택 기준(40% 감소) 측정용이라
        # 정책과 무관하게 항상 채운다.
        self.last_stats = ASRComputeStats()

    def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]:
        if self.policy == "local_agreement":
            return self._stream_local_agreement(audio)
        return self._stream_greedy(audio)

    async def _stream_greedy(
        self, audio: AsyncIterator[AudioChunk]
    ) -> AsyncIterator[TranscriptEvent]:
        stats = self.last_stats = ASRComputeStats()
        buffer = bytearray()
        pending_s = 0.0
        async for chunk in audio:
            _validate(chunk)
            buffer.extend(chunk.data)
            stats.record_input(chunk.duration)
            pending_s += chunk.duration
            if pending_s >= self.partial_interval_s:
                pending_s = 0.0
                text = await asyncio.to_thread(self._transcribe, bytes(buffer), stats)
                if text:
                    yield TranscriptEvent(text=text, is_final=False)

        if buffer:
            text = await asyncio.to_thread(self._transcribe, bytes(buffer), stats)
            self._log_stats()
            yield TranscriptEvent(text=text, is_final=True)

    async def _stream_local_agreement(
        self, audio: AsyncIterator[AudioChunk]
    ) -> AsyncIterator[TranscriptEvent]:
        stream = LocalAgreementStream(
            self._transcribe_words,
            sample_rate=WHISPER_SAMPLE_RATE,
            buffer_trimming_s=self.buffer_trimming_s,
        )
        self.last_stats = stream.stats
        pending_s = 0.0
        async for chunk in audio:
            _validate(chunk)
            stream.insert_audio(chunk.data)
            pending_s += chunk.duration
            if pending_s >= self.partial_interval_s:
                pending_s = 0.0
                # partial로는 확정된 접두사만 내보낸다 — 한 번 나간 단어는 바뀌지 않는다.
                if await asyncio.to_thread(stream.process):
                    yield TranscriptEvent(text=stream.text(), is_final=False)

        if stream.stats.utterance_audio_s > 0:
            text = await asyncio.to_thread(stream.finish)
            self._log_stats()
            yield TranscriptEvent(text=text, is_final=True)

    def _log_stats(self) -> None:
        logger.info(
            "asr compute: policy=%s calls=%d decoded=%.2fs utterance=%.2fs ratio=%.2fx",
            self.policy,
            self.last_stats.transcribe_calls,
            self.last_stats.decoded_audio_s,
            self.last_stats.utterance_audio_s,
            self.last_stats.decode_ratio,
        )

    def _transcribe(self, pcm: bytes, stats: ASRComputeStats) -> str:
        samples = _to_samples(pcm)
        stats.record_transcribe(len(samples) / WHISPER_SAMPLE_RATE)
        segments, _info = self.model.transcribe(
            samples, language=self.language, beam_size=self.beam_size
        )
        return "".join(segment.text for segment in segments).strip()

    def _transcribe_words(self, pcm: bytes, init_prompt: str) -> Hypothesis:
        """단어 타임스탬프까지 받아오는 전사. LocalAgreement의 버퍼 절단에 필요하다.

        word_timestamps는 cross-attention DTW 정렬을 추가로 돌기 때문에 공짜가
        아니다(발화당 수십 ms 수준). greedy 경로는 타임스탬프를 쓰지 않으므로
        켜지 않는다.
        """
        segments, _info = self.model.transcribe(
            _to_samples(pcm),
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,
            initial_prompt=init_prompt or None,
        )
        words: list[TimedWord] = []
        segment_ends: list[float] = []
        for segment in segments:
            segment_ends.append(segment.end)
            for word in segment.words or ():
                words.append(TimedWord(word.start, word.end, word.word))
        return Hypothesis(words=words, segment_ends=segment_ends)


def _validate(chunk: AudioChunk) -> None:
    if chunk.sample_rate != WHISPER_SAMPLE_RATE or chunk.channels != 1:
        raise ValueError(
            f"expected {WHISPER_SAMPLE_RATE}Hz mono s16le, "
            f"got {chunk.sample_rate}Hz {chunk.channels}ch"
        )


def _to_samples(pcm: bytes) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
