"""Nemotron streaming ASR: 청킹 경계와 partial/final 계약 (실모델 없이).

실제 가중치는 2.55GB이고 GPU를 잡는다. 여기서 검증할 것은 모델 품질이 아니라
"모델 카드 예제와 같은 창 경계로 자르는가"와 "FasterWhisperASR와 같은 스트리밍
계약을 지키는가"이므로, transformers를 통째로 가짜로 갈아끼운다.

기하 상수는 실제 processor에서 뽑아 적었다 (2026-08-19,
`AutoProcessor.from_pretrained(...).set_num_lookahead_tokens(3)`):

    supported_num_lookahead_tokens = [3, 0, 6, 13]   ← 1(160ms)은 없다
    lookahead=3: first(samples=4040, mel=25)  per(samples=5520, mel=32)
    feature_extractor: sampling_rate=16000, hop_length=160, n_fft=512
"""

from __future__ import annotations

import queue
import sys
import types
from collections.abc import AsyncIterator

import numpy as np
import pytest

from nobody_stream.asr.nemotron_asr import (
    LOOKAHEAD_CHUNK_MS,
    _StreamingChunker,
    _strip_lang_tags,
)
from nobody_stream.core.types import AudioChunk

GEOMETRY = {
    "num_samples_first": 4040,
    "num_mel_frames_first": 25,
    "num_samples_per": 5520,
    "num_mel_frames_per": 32,
    "hop_length": 160,
    "n_fft": 512,
}
SAMPLE_RATE = 16_000


# --------------------------------------------------------------------------- #
# 청킹 (순수 로직, 모델 무관)
# --------------------------------------------------------------------------- #


def reference_windows(audio: np.ndarray) -> list[np.ndarray]:
    """모델 카드 streaming 예제의 슬라이싱을 그대로 옮긴 것 (정답 역할)."""
    windows = [audio[: GEOMETRY["num_samples_first"]]]
    mel_frame_idx = GEOMETRY["num_mel_frames_first"]
    start = mel_frame_idx * GEOMETRY["hop_length"] - GEOMETRY["n_fft"] // 2
    while (end := start + GEOMETRY["num_samples_per"]) <= audio.shape[0]:
        windows.append(audio[start:end])
        mel_frame_idx += GEOMETRY["num_mel_frames_per"]
        start = mel_frame_idx * GEOMETRY["hop_length"] - GEOMETRY["n_fft"] // 2
    return windows


def make_chunker() -> _StreamingChunker:
    return _StreamingChunker(**GEOMETRY)


def test_windows_match_model_card_slicing() -> None:
    # 10초 발화를 100ms(=1600 샘플)씩 흘려 넣어도 창 경계가 전체 배열 슬라이싱과 같아야 한다
    audio = np.arange(SAMPLE_RATE * 10, dtype=np.float32)
    chunker = make_chunker()

    produced: list[np.ndarray] = []
    for offset in range(0, audio.size, 1600):
        produced.extend(chunker.push(audio[offset : offset + 1600]))

    expected = reference_windows(audio)
    assert len(produced) == len(expected)
    for got, want in zip(produced, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_window_boundaries_overlap_by_stft_padding() -> None:
    # 창은 n_fft//2 만큼 겹친다. 이걸 무시하고 소비한 샘플을 버리면 경계가 밀린다.
    audio = np.arange(SAMPLE_RATE * 3, dtype=np.float32)
    windows = reference_windows(audio)

    first_end = GEOMETRY["num_samples_first"]
    second_start = (
        GEOMETRY["num_mel_frames_first"] * GEOMETRY["hop_length"] - GEOMETRY["n_fft"] // 2
    )
    assert second_start < first_end  # 겹침
    assert windows[1][0] == second_start
    # 창 하나가 전진시키는 오디오 = 320ms
    advance = GEOMETRY["num_mel_frames_per"] * GEOMETRY["hop_length"]
    assert advance / SAMPLE_RATE * 1000 == LOOKAHEAD_CHUNK_MS[3]


def test_rolling_buffer_does_not_grow_with_utterance_length() -> None:
    """whisper 어댑터와의 핵심 차이 — 버퍼도 계산량도 발화 길이에 비례하지 않는다."""
    chunker = make_chunker()
    peaks = []
    for _ in range(600):  # 60초
        chunker.push(np.zeros(1600, dtype=np.float32))
        peaks.append(chunker.buffered_samples)

    assert chunker.total_samples == 600 * 1600
    # 창 하나 + 한 번의 push 분량이면 충분하다
    assert max(peaks) <= GEOMETRY["num_samples_per"] + 1600


def test_flush_pads_tail_instead_of_dropping_it() -> None:
    chunker = make_chunker()
    # 첫 창 + 자투리 100 샘플
    chunker.push(np.ones(GEOMETRY["num_samples_first"] + 100, dtype=np.float32))
    tail = chunker.flush()

    assert len(tail) == 1
    assert tail[0].size == GEOMETRY["num_samples_per"]  # mel frame 수를 맞추려면 창 길이 고정
    assert tail[0][0] == 1.0  # 실제 오디오로 시작하고
    assert tail[0][-1] == 0.0  # 뒤는 무음 패딩


def test_flush_emits_nothing_when_everything_consumed() -> None:
    chunker = make_chunker()
    exact = GEOMETRY["num_mel_frames_first"] * GEOMETRY["hop_length"] - GEOMETRY["n_fft"] // 2
    chunker.push(np.zeros(exact, dtype=np.float32))
    chunker.flush()
    assert chunker.flush() == []


def test_short_utterance_becomes_one_padded_window() -> None:
    # 첫 창(약 253ms)보다 짧은 발화도 버리지 않는다
    chunker = make_chunker()
    assert chunker.push(np.ones(1600, dtype=np.float32)) == []

    windows = chunker.flush()
    assert len(windows) == 1
    assert windows[0].size == GEOMETRY["num_samples_first"]


def test_strip_lang_tags() -> None:
    assert _strip_lang_tags("안녕하세요.<ko-KR>") == "안녕하세요."
    assert _strip_lang_tags(" 네. ") == "네."
    # 태그처럼 안 생긴 건 건드리지 않는다
    assert _strip_lang_tags("a<b 그리고 c>d") == "a<b 그리고 c>d"


# --------------------------------------------------------------------------- #
# 스트리밍 계약 (transformers를 통째로 가짜로 교체)
# --------------------------------------------------------------------------- #


class FakeInputs(dict):
    @property
    def input_features(self) -> np.ndarray:
        return self["input_features"]

    def to(self, device: object, dtype: object = None) -> FakeInputs:
        return self


class FakeFeatureExtractor:
    sampling_rate = SAMPLE_RATE
    hop_length = GEOMETRY["hop_length"]
    n_fft = GEOMETRY["n_fft"]


class FakeProcessor:
    """실제 Nemotron3_5AsrProcessor의 스트리밍 관련 표면만 흉내낸다."""

    supported_num_lookahead_tokens = [3, 0, 6, 13]

    def __init__(self) -> None:
        self.feature_extractor = FakeFeatureExtractor()
        self.tokenizer = object()
        self.num_lookahead_tokens = 3
        self.calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: object) -> FakeProcessor:
        return cls()

    def set_num_lookahead_tokens(self, n: int) -> None:
        if n not in self.supported_num_lookahead_tokens:
            raise ValueError(f"`num_lookahead_tokens={n}` is not supported by this model.")
        self.num_lookahead_tokens = n

    @property
    def streaming_latency_ms(self) -> int:
        return LOOKAHEAD_CHUNK_MS[self.num_lookahead_tokens]

    num_samples_first_audio_chunk = GEOMETRY["num_samples_first"]
    num_mel_frames_first_audio_chunk = GEOMETRY["num_mel_frames_first"]
    num_samples_per_audio_chunk = GEOMETRY["num_samples_per"]
    num_mel_frames_per_audio_chunk = GEOMETRY["num_mel_frames_per"]

    def __call__(self, audio: np.ndarray, **kwargs: object) -> FakeInputs:
        self.calls.append({"samples": int(audio.size), **kwargs})
        mel_frames = int(audio.size) // GEOMETRY["hop_length"]
        return FakeInputs(
            input_features=np.zeros((1, mel_frames, 128), dtype=np.float32),
            attention_mask=np.ones((1, mel_frames), dtype=np.int64),
        )


class FakeStreamer:
    """transformers.TextIteratorStreamer와 같은 블로킹 이터레이터 계약."""

    def __init__(self, tokenizer: object, skip_special_tokens: bool = True, timeout: float = 5.0):
        self.queue: queue.Queue = queue.Queue()
        self.timeout = timeout
        self.stop_signal = None

    def put_text(self, text: str) -> None:
        self.queue.put(text, timeout=self.timeout)

    def end(self) -> None:
        self.queue.put(self.stop_signal, timeout=self.timeout)

    def __iter__(self) -> FakeStreamer:
        return self

    def __next__(self) -> str:
        value = self.queue.get(timeout=self.timeout)
        if value is self.stop_signal:
            raise StopIteration
        return value


class FakeModel:
    """input_features 제너레이터를 소비하며 창마다 토큰 하나를 흘린다."""

    device = "cpu"
    dtype = "float32"
    tokens = ["안녕", "하세요", ", 반갑", "습니다."]
    raise_on_generate: BaseException | None = None

    def __init__(self) -> None:
        self.consumed: list[tuple[int, int]] = []  # (mel_frames, feature_dim)

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: object) -> FakeModel:
        instance = cls()
        instance.load_kwargs = kwargs
        return instance

    def generate(self, **kwargs: object) -> None:
        streamer = kwargs["streamer"]
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        for index, features in enumerate(kwargs["input_features"]):
            self.consumed.append((features.shape[1], features.shape[2]))
            streamer.put_text(self.tokens[index % len(self.tokens)])
        streamer.end()


@pytest.fixture
def nemotron(monkeypatch: pytest.MonkeyPatch):
    """transformers를 가짜 모듈로 갈아끼운 뒤 어댑터 클래스를 돌려준다."""
    module = types.ModuleType("transformers")
    module.AutoProcessor = FakeProcessor
    module.AutoModelForRNNT = FakeModel
    module.TextIteratorStreamer = FakeStreamer
    monkeypatch.setitem(sys.modules, "transformers", module)

    from nobody_stream.asr.nemotron_asr import NemotronStreamingASR

    return NemotronStreamingASR


async def audio_stream(duration_s: float, sample_rate: int = SAMPLE_RATE) -> AsyncIterator:
    """100ms 청크로 흘려 넣는다 (WS 세션과 같은 입력 형태)."""
    frames = sample_rate // 10
    for _ in range(int(duration_s * 10)):
        yield AudioChunk(data=b"\x01\x00" * frames, sample_rate=sample_rate)


async def empty_stream() -> AsyncIterator:
    return
    yield  # pragma: no cover


async def test_partials_then_single_final(nemotron) -> None:
    asr = nemotron(device="cpu")
    events = [event async for event in asr.stream(audio_stream(2.0))]

    assert len(events) >= 2
    assert [e.is_final for e in events] == [False] * (len(events) - 1) + [True]
    # partial은 whisper 어댑터와 동일하게 "누적 전문"이다 (델타가 아니다)
    texts = [e.text for e in events]
    assert texts == sorted(texts, key=len)
    assert all(texts[i].startswith(texts[i - 1]) for i in range(1, len(texts)))
    assert events[-1].text == texts[-1]


async def test_one_processor_call_per_window_not_per_second(nemotron) -> None:
    """재전사가 사라졌는지 — 창 개수만큼만 feature 추출이 일어나야 한다."""
    asr = nemotron(device="cpu")
    events = [event async for event in asr.stream(audio_stream(5.0))]

    windows = make_chunker()
    expected = 0
    for _ in range(50):
        expected += len(windows.push(np.zeros(1600, dtype=np.float32)))
    expected += len(windows.flush())

    assert len(asr.processor.calls) == expected
    assert len(asr.model.consumed) == expected
    # partial 수는 창 수를 넘지 않는다 (창 하나당 최대 하나)
    assert sum(not e.is_final for e in events) <= expected


async def test_first_window_is_flagged_and_mel_sliced(nemotron) -> None:
    asr = nemotron(device="cpu")
    [event async for event in asr.stream(audio_stream(2.0))]

    calls = asr.processor.calls
    assert calls[0]["is_first_audio_chunk"] is True
    assert calls[0]["samples"] == GEOMETRY["num_samples_first"]
    assert all(c["is_first_audio_chunk"] is False for c in calls[1:])
    assert all(c["is_streaming"] is True for c in calls)
    assert all(c["language"] == "ko-KR" for c in calls)
    # 첫 창은 앞 num_mel_frames_first개 mel만 넘긴다
    assert asr.model.consumed[0][0] == GEOMETRY["num_mel_frames_first"]


async def test_no_audio_emits_no_events(nemotron) -> None:
    """FasterWhisperASR와 동일: 버퍼가 비면 final도 내지 않는다."""
    asr = nemotron(device="cpu")
    assert [event async for event in asr.stream(empty_stream())] == []


async def test_utterance_shorter_than_first_window_still_finalizes(nemotron) -> None:
    asr = nemotron(device="cpu")
    events = [event async for event in asr.stream(audio_stream(0.1))]

    assert len(asr.processor.calls) == 1
    assert events[-1].is_final
    assert events[-1].text == FakeModel.tokens[0]


async def test_language_tags_are_stripped_from_output(nemotron, monkeypatch) -> None:
    monkeypatch.setattr(FakeModel, "tokens", ["안녕하세요", "<ko-KR>"])
    asr = nemotron(device="cpu")
    events = [event async for event in asr.stream(audio_stream(2.0))]

    assert "<ko-KR>" not in events[-1].text


async def test_partial_interval_throttles_emission(nemotron) -> None:
    asr = nemotron(device="cpu", partial_interval_s=999.0)
    events = [event async for event in asr.stream(audio_stream(5.0))]

    # 첫 partial 하나만 나가고 나머지는 눌린다. final은 항상 나온다.
    assert sum(not e.is_final for e in events) == 1
    assert events[-1].is_final


async def test_generate_failure_propagates(nemotron, monkeypatch) -> None:
    monkeypatch.setattr(FakeModel, "raise_on_generate", RuntimeError("CUDA OOM"))
    asr = nemotron(device="cpu")

    with pytest.raises(RuntimeError, match="CUDA OOM"):
        [event async for event in asr.stream(audio_stream(2.0))]


async def test_wrong_sample_rate_is_rejected(nemotron) -> None:
    asr = nemotron(device="cpu")

    with pytest.raises(ValueError, match="16000Hz mono"):
        [event async for event in asr.stream(audio_stream(2.0, sample_rate=8_000))]


def test_att_context_size_selects_lookahead(nemotron) -> None:
    asr = nemotron(device="cpu", att_context_size=[56, 6])

    assert asr.num_lookahead_tokens == 6
    assert asr.chunk_ms == 560
    assert asr.streaming_latency_ms == 560


def test_unsupported_lookahead_is_rejected_with_the_supported_list(nemotron) -> None:
    # 모델 카드 본문의 [56,1](160ms)은 processor가 실제로는 거부한다
    with pytest.raises(ValueError, match=r"\[0, 3, 6, 13\]"):
        nemotron(device="cpu", att_context_size=[56, 1])

    with pytest.raises(ValueError, match="must be"):
        nemotron(device="cpu", att_context_size=[56])
