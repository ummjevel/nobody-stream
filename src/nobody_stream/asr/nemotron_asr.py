"""Nemotron 3.5 ASR streaming 0.6B 기반 true-streaming ASR (실험 후보 B).

faster-whisper 어댑터는 누적 버퍼를 주기적으로 재전사해서 partial을 만든다 —
발화가 길어질수록 비용이 O(n^2)로 늘어난다. 이 모델은 cache-aware
FastConformer-RNNT라 인코더 캐시를 재사용하면서 **새로 들어온 창만** 계산한다.
비용이 O(n)이 되고, 재전사 구조 자체가 사라진다.

API 출처: HuggingFace 모델 카드 `nvidia/nemotron-3.5-asr-streaming-0.6b`의
"Streaming Transcription" 예제 (transformers>=5.13, `AutoModelForRNNT` +
`AutoProcessor` + `TextIteratorStreamer`). NeMo(`nemo_toolkit[asr]`) 경로도
있지만 `git+https://github.com/NVIDIA/NeMo.git@main` 설치를 요구해서 재현성이
떨어지므로 쓰지 않는다.

모델 카드 예제는 오디오 전체를 numpy 배열로 들고 있다고 가정하고 인덱스를
되감아 슬라이스한다. 실시간 입력에서는 그럴 수 없어서 같은 창 경계를 재현하는
롤링 버퍼(`_StreamingChunker`)를 두고, 블로킹 API인 `model.generate`는 워커
스레드에서 돌리며 큐로 창을 밀어 넣는다.

heavy dependency(transformers/torch)는 생성자에서 lazy import —
`scripts/local/setup_nemotron_wsl.sh`가 만드는 `~/venvs/nemo` 전용이다.
"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import re
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nobody_stream.core.interfaces import ASR
from nobody_stream.core.types import AudioChunk, TranscriptEvent, now

NEMOTRON_SAMPLE_RATE = 16_000
DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"

# att_context_size = [56, N]의 N(= lookahead token 수) → 실제 청크 길이.
# 주의: processor_config.json의 supported_num_lookahead_tokens는 [3, 0, 6, 13]이다.
# 모델 카드 본문이 언급하는 160ms([56,1])는 HF processor 경로에서 선택할 수 없다.
LOOKAHEAD_CHUNK_MS: dict[int, int] = {0: 80, 3: 320, 6: 560, 13: 1120}
DEFAULT_NUM_LOOKAHEAD_TOKENS = 3  # processor_config.json의 default_num_lookahead_tokens

# language="auto"로 돌리면 문장 뒤에 <ko-KR> 같은 태그가 붙는다(NeMo CLI의
# strip_lang_tags에 해당). 명시 지정이면 보통 안 나오지만 방어적으로 제거한다.
_LANG_TAG = re.compile(r"<[a-z]{2,3}(?:-[A-Za-z]{2,4})?>")

_STOP = object()


def _strip_lang_tags(text: str) -> str:
    return _LANG_TAG.sub("", text).strip()


class _StreamingChunker:
    """샘플 스트림을 cache-aware 인코더가 기대하는 창(window) 단위로 자른다.

    모델 카드 예제의 창 경계를 그대로 재현한다::

        1번째 창: audio[:num_samples_first]   (mel은 앞 num_mel_frames_first개만 사용)
        k번째 창: audio[start:start + num_samples_per]
                  start = mel_frame_idx * hop_length - n_fft // 2

    `start`가 mel frame 기준으로만 전진하기 때문에 창끼리 n_fft//2 만큼 겹친다
    (STFT center padding 보정). 즉 "이미 넘긴 샘플"을 바로 버리면 안 되고,
    다음 창의 시작점 이전만 버리는 롤링 버퍼가 필요하다. 버퍼가 발화 길이에
    비례해 자라지 않는다는 게 whisper 어댑터와의 핵심 차이다.
    """

    def __init__(
        self,
        *,
        num_samples_first: int,
        num_mel_frames_first: int,
        num_samples_per: int,
        num_mel_frames_per: int,
        hop_length: int,
        n_fft: int,
    ) -> None:
        self.num_samples_first = num_samples_first
        self.num_mel_frames_first = num_mel_frames_first
        self.num_samples_per = num_samples_per
        self.num_mel_frames_per = num_mel_frames_per
        self.hop_length = hop_length
        self.n_fft = n_fft

        self._buffer = np.zeros(0, dtype=np.float32)
        self._origin = 0  # _buffer[0]의 절대 샘플 인덱스
        self._total = 0  # 지금까지 받은 총 샘플 수
        self._start = 0  # 다음 창의 절대 시작 인덱스
        self._window = num_samples_first
        self._mel_frame_idx = 0
        self._first = True

    @property
    def total_samples(self) -> int:
        return self._total

    @property
    def buffered_samples(self) -> int:
        """롤링 버퍼가 실제로 들고 있는 샘플 수 (발화 길이에 비례하지 않아야 한다)."""
        return int(self._buffer.size)

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        """새 샘플을 넣고, 완성된 창을 순서대로 돌려준다."""
        self._buffer = np.concatenate((self._buffer, samples.astype(np.float32, copy=False)))
        self._total += int(samples.size)

        windows: list[np.ndarray] = []
        while self._start + self._window <= self._total:
            lo = self._start - self._origin
            windows.append(self._buffer[lo : lo + self._window].copy())
            self._advance()
            self._trim()
        return windows

    def flush(self) -> list[np.ndarray]:
        """스트림 종료 시 남은 꼬리를 무음 패딩해 창 하나로 만든다.

        모델 카드 예제는 마지막 자투리를 그냥 버린다(`while end_idx < len(audio)`).
        오프라인 전사라면 무해하지만 실시간에서는 발화 끝 최대 한 청크(설정에 따라
        80ms~1.12s)가 통째로 날아간다. 창 길이에 맞춰 0으로 패딩하면 mel frame 수가
        정확히 맞으므로 캐시 정렬을 깨지 않고 꼬리를 살릴 수 있다.
        """
        if self._total <= self._start:
            return []
        lo = self._start - self._origin
        tail = self._buffer[lo : lo + self._window]
        padded = np.zeros(self._window, dtype=np.float32)
        padded[: tail.size] = tail
        self._advance()
        self._trim()
        return [padded]

    def _advance(self) -> None:
        if self._first:
            self._first = False
            self._mel_frame_idx = self.num_mel_frames_first
        else:
            self._mel_frame_idx += self.num_mel_frames_per
        self._start = self._mel_frame_idx * self.hop_length - self.n_fft // 2
        self._window = self.num_samples_per

    def _trim(self) -> None:
        drop = self._start - self._origin
        if drop > 0:
            self._buffer = self._buffer[drop:]
            self._origin = self._start


@dataclass
class _Run:
    """generate() 워커 스레드 하나의 상태."""

    windows: queue.Queue[np.ndarray | None] = field(default_factory=queue.Queue)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    streamer: Any = None
    thread: threading.Thread | None = None
    error: BaseException | None = None
    abort: bool = False


class NemotronStreamingASR(ASR):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        language: str = "ko-KR",
        device: str = "auto",
        compute_type: str = "default",
        num_lookahead_tokens: int = DEFAULT_NUM_LOOKAHEAD_TOKENS,
        att_context_size: list[int] | None = None,
        partial_interval_s: float = 0.0,
        chunk_timeout_s: float = 60.0,
    ) -> None:
        """num_lookahead_tokens: att_context_size [56, N]의 N. 클수록 정확하고 느리다.

        설정 파일 가독성을 위해 `att_context_size: [56, 6]` 형태로 줘도 같다.
        둘 다 주면 att_context_size가 이긴다.

        partial_interval_s: partial 방출 최소 간격. whisper 어댑터에서는 이 값이
        곧 재전사 주기(=GPU 부하)였지만 여기서는 이미 계산된 텍스트를 얼마나 자주
        내보낼지일 뿐이라 기본값 0(청크마다)이 공짜다.
        """
        from transformers import AutoModelForRNNT, AutoProcessor

        if att_context_size is not None:
            if len(att_context_size) != 2:
                raise ValueError(f"att_context_size must be [left, right], got {att_context_size}")
            num_lookahead_tokens = int(att_context_size[1])
        if num_lookahead_tokens not in LOOKAHEAD_CHUNK_MS:
            raise ValueError(
                f"num_lookahead_tokens={num_lookahead_tokens} is not supported; "
                f"choose one of {sorted(LOOKAHEAD_CHUNK_MS)} (att_context_size [56, N]). "
                "모델 카드가 언급하는 [56,1](160ms)은 processor_config.json의 "
                "supported_num_lookahead_tokens에 없다."
            )

        self.processor = AutoProcessor.from_pretrained(model)
        self.processor.set_num_lookahead_tokens(num_lookahead_tokens)

        load_kwargs: dict[str, Any] = {"device_map": device}
        if compute_type not in ("default", "auto"):
            load_kwargs["dtype"] = compute_type
        self.model = AutoModelForRNNT.from_pretrained(model, **load_kwargs)

        self.language = language
        self.num_lookahead_tokens = num_lookahead_tokens
        self.chunk_ms = LOOKAHEAD_CHUNK_MS[num_lookahead_tokens]
        self.partial_interval_s = partial_interval_s
        self.chunk_timeout_s = chunk_timeout_s

    @property
    def streaming_latency_ms(self) -> float:
        """processor가 보고하는 이론 스트리밍 지연 (청크 길이 + lookahead)."""
        return float(self.processor.streaming_latency_ms)

    def _new_chunker(self) -> _StreamingChunker:
        feature_extractor = self.processor.feature_extractor
        return _StreamingChunker(
            num_samples_first=self.processor.num_samples_first_audio_chunk,
            num_mel_frames_first=self.processor.num_mel_frames_first_audio_chunk,
            num_samples_per=self.processor.num_samples_per_audio_chunk,
            num_mel_frames_per=self.processor.num_mel_frames_per_audio_chunk,
            hop_length=feature_extractor.hop_length,
            n_fft=feature_extractor.n_fft,
        )

    async def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]:
        """FasterWhisperASR와 동일한 계약: partial 여러 번 → 스트림 끝에서 final 1회.

        partial 텍스트는 whisper 어댑터와 맞춰 **누적 전문**이다(델타가 아니다).
        오디오가 한 조각도 안 들어오면 final도 내지 않는다.
        """
        run = _Run()
        chunker = self._new_chunker()
        feeder = asyncio.create_task(self._feed(audio, chunker, run))
        parts: list[str] = []
        last_partial = 0.0

        try:
            await run.ready.wait()
            if run.thread is None:
                await feeder  # 예외가 있었다면 여기서 터진다
                return

            async for delta in self._drain(run):
                parts.append(delta)
                text = _strip_lang_tags("".join(parts))
                stamp = now()
                if text and stamp - last_partial >= self.partial_interval_s:
                    last_partial = stamp
                    yield TranscriptEvent(text=text, is_final=False)

            await feeder
            yield TranscriptEvent(text=_strip_lang_tags("".join(parts)), is_final=True)
        finally:
            # barge-in 등으로 소비자가 제너레이터를 버리면 워커 스레드가 큐에서
            # 영원히 대기한다. 중단 플래그 + sentinel로 반드시 빠져나오게 한다.
            run.abort = True
            run.windows.put(None)
            feeder.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await feeder

    async def _feed(
        self, audio: AsyncIterator[AudioChunk], chunker: _StreamingChunker, run: _Run
    ) -> None:
        """오디오를 창으로 잘라 워커 스레드에 밀어 넣는다 (첫 창에서 generate 기동)."""
        try:
            async for chunk in audio:
                if chunk.sample_rate != NEMOTRON_SAMPLE_RATE or chunk.channels != 1:
                    raise ValueError(
                        f"expected {NEMOTRON_SAMPLE_RATE}Hz mono s16le, "
                        f"got {chunk.sample_rate}Hz {chunk.channels}ch"
                    )
                for window in chunker.push(_to_float32(chunk.data)):
                    await self._push_window(window, run)
                if run.abort:
                    return

            for window in chunker.flush():
                await self._push_window(window, run)
        finally:
            run.windows.put(None)
            # 첫 창을 못 채웠거나 예외가 났을 때도 소비자를 반드시 깨운다
            run.ready.set()

    async def _push_window(self, window: np.ndarray, run: _Run) -> None:
        if run.thread is None:
            await asyncio.to_thread(self._start_generate, window, run)
            run.ready.set()
        else:
            run.windows.put(window)

    def _start_generate(self, first_window: np.ndarray, run: _Run) -> None:
        """첫 창으로 언어 프롬프트/마스크를 만들고 generate 스레드를 띄운다.

        `model.generate`는 블로킹이고 input_features를 **동기 제너레이터**로 받는다.
        그래서 generate 자체를 스레드에 넣고 이벤트 루프는 큐로만 대화한다.
        feature 추출(processor 호출)도 그 스레드 안에서 돌아 루프를 막지 않는다.
        """
        from transformers import TextIteratorStreamer

        first_inputs = self.processor(
            first_window,
            sampling_rate=NEMOTRON_SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=True,
            language=self.language,
            return_tensors="pt",
        )
        first_inputs = first_inputs.to(self.model.device, dtype=self.model.dtype)
        first_features = first_inputs.input_features[
            :, : self.processor.num_mel_frames_first_audio_chunk, :
        ]

        run.streamer = TextIteratorStreamer(
            self.processor.tokenizer, skip_special_tokens=True, timeout=self.chunk_timeout_s
        )
        generate_kwargs = {
            **first_inputs,
            "input_features": self._window_features(first_features, run),
            "streamer": run.streamer,
        }
        run.thread = threading.Thread(
            target=self._generate, args=(generate_kwargs, run), daemon=True
        )
        run.thread.start()

    def _window_features(self, first_features: Any, run: _Run) -> Iterator[Any]:
        """generate가 소비하는 동기 제너레이터. 워커 스레드 안에서 돈다."""
        yield first_features
        while True:
            window = run.windows.get()
            if window is None or run.abort:
                return
            inputs = self.processor(
                window,
                sampling_rate=NEMOTRON_SAMPLE_RATE,
                is_streaming=True,
                is_first_audio_chunk=False,
                language=self.language,
                return_tensors="pt",
            )
            yield inputs.to(self.model.device, dtype=self.model.dtype).input_features

    def _generate(self, generate_kwargs: dict[str, Any], run: _Run) -> None:
        try:
            self.model.generate(**generate_kwargs)
        except BaseException as exc:  # noqa: BLE001 - 소비자 쪽에서 다시 던진다
            run.error = exc
        finally:
            # generate가 예외로 죽으면 end()가 안 불려 소비자가 timeout까지 매달린다
            with contextlib.suppress(Exception):
                run.streamer.end()

    async def _drain(self, run: _Run) -> AsyncIterator[str]:
        """TextIteratorStreamer(블로킹 이터레이터)를 이벤트 루프에서 소비한다."""
        iterator = iter(run.streamer)
        while True:
            item = await asyncio.to_thread(_next_or_stop, iterator)
            if item is _STOP:
                break
            yield item
        if run.error is not None:
            raise run.error


def _to_float32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _next_or_stop(iterator: Iterator[str]) -> Any:
    try:
        return next(iterator)
    except StopIteration:
        return _STOP
