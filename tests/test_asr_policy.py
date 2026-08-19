"""FasterWhisperASR의 policy 스위치 배선 (모델은 가짜로 대체).

여기서 보는 것은 정책 로직이 아니라 배선이다 — 어떤 정책일 때 어떤 인자로
transcribe가 불리고, partial/final 이벤트가 어떻게 나가고, 연산량 카운터가
채워지는가. 확정/절단 로직 자체는 test_local_agreement.py 담당.
"""

from __future__ import annotations

import sys
import types
from collections.abc import AsyncIterator
from typing import Any

import pytest

from nobody_stream.core.types import AudioChunk

SAMPLE_RATE = 16_000
WORDS = ["오늘", "날씨", "어떤지", "알려", "주시면", "정말", "감사", "하겠", "습니", "다"]
WORD_S = 0.5
FULL_TEXT = "".join(WORDS)
CHUNK_S = 0.5


class FakeWhisperModel:
    """길이만 보고 그만큼의 단어를 돌려주는 가짜 whisper.

    창은 항상 발화 시작에서 열린다고 가정한다 (이 테스트는 트리밍을 끄고 쓴다).
    """

    instances: list[FakeWhisperModel] = []

    def __init__(self, model: str, **kwargs: Any) -> None:
        self.model = model
        self.init_kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        FakeWhisperModel.instances.append(self)

    def transcribe(self, samples: Any, **kwargs: Any) -> tuple[list[Any], Any]:
        seconds = len(samples) / SAMPLE_RATE
        self.calls.append({"seconds": seconds, **kwargs})
        words = [
            types.SimpleNamespace(start=i * WORD_S, end=(i + 1) * WORD_S, word=text)
            for i, text in enumerate(WORDS)
            if (i + 1) * WORD_S <= seconds + 1e-6
        ]
        segments = [
            types.SimpleNamespace(
                text="".join(x.word for x in group), end=group[-1].end, words=group
            )
            for group in (words[i : i + 2] for i in range(0, len(words), 2))
        ]
        return segments, types.SimpleNamespace(language="ko")


@pytest.fixture
def fake_whisper(monkeypatch: pytest.MonkeyPatch) -> type[FakeWhisperModel]:
    """`from faster_whisper import WhisperModel`이 가짜를 집게 만든다."""
    FakeWhisperModel.instances = []
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return FakeWhisperModel


async def audio_stream(seconds: float = 5.0) -> AsyncIterator[AudioChunk]:
    chunk = b"\x00" * (int(CHUNK_S * SAMPLE_RATE) * 2)
    for _ in range(int(seconds / CHUNK_S)):
        yield AudioChunk(data=chunk, sample_rate=SAMPLE_RATE)


async def collect(asr: Any) -> tuple[list[str], str]:
    partials: list[str] = []
    final = ""
    async for event in asr.stream(audio_stream()):
        if event.is_final:
            final = event.text
        else:
            partials.append(event.text)
    return partials, final


def build(fake: type[FakeWhisperModel], **kwargs: Any) -> Any:
    from nobody_stream.asr import FasterWhisperASR

    return FasterWhisperASR(model="fake", partial_interval_s=CHUNK_S, **kwargs)


def test_unknown_policy_fails_before_loading_the_model(
    fake_whisper: type[FakeWhisperModel],
) -> None:
    from nobody_stream.asr import FasterWhisperASR

    with pytest.raises(ValueError, match="unknown asr policy"):
        FasterWhisperASR(model="fake", policy="localagreement")
    # 오타 때문에 수십 초짜리 모델 로딩을 기다리게 두지 않는다
    assert fake_whisper.instances == []


async def test_greedy_is_the_default_and_unchanged(
    fake_whisper: type[FakeWhisperModel],
) -> None:
    asr = build(fake_whisper)
    assert asr.policy == "greedy"

    partials, final = await collect(asr)

    assert final == FULL_TEXT
    # 누적 버퍼 전체를 매번 다시 뱉으므로 partial이 통째로 자란다
    assert partials[-1] == FULL_TEXT
    # 단어 타임스탬프는 greedy에 필요 없다 (DTW 정렬 비용을 내지 않는다)
    assert all(not call.get("word_timestamps") for call in fake_whisper.instances[0].calls)


async def test_local_agreement_emits_stable_partials(
    fake_whisper: type[FakeWhisperModel],
) -> None:
    asr = build(fake_whisper, policy="local_agreement", buffer_trimming_s=99.0)

    partials, final = await collect(asr)

    assert final == FULL_TEXT
    # 한 번 나간 partial은 뒤집히지 않는다 — 항상 다음 partial의 접두사다
    for earlier, later in zip(partials, partials[1:], strict=False):
        assert later.startswith(earlier)
    # 확정된 접두사만 내보내므로 마지막 partial은 final보다 뒤처져 있다
    assert final.startswith(partials[-1])
    assert all(call.get("word_timestamps") for call in fake_whisper.instances[0].calls)


async def test_local_agreement_skips_the_final_full_re_decode(
    fake_whisper: type[FakeWhisperModel],
) -> None:
    """같은 조건에서 greedy는 발화 전체를 한 번 더 돈다."""
    greedy = build(fake_whisper)
    await collect(greedy)
    local = build(fake_whisper, policy="local_agreement", buffer_trimming_s=99.0)
    await collect(local)

    assert greedy.last_stats.transcribe_calls == local.last_stats.transcribe_calls + 1
    assert local.last_stats.decoded_audio_s < greedy.last_stats.decoded_audio_s
    assert local.last_stats.utterance_audio_s == greedy.last_stats.utterance_audio_s == 5.0


async def test_stats_are_reset_per_utterance(fake_whisper: type[FakeWhisperModel]) -> None:
    asr = build(fake_whisper, policy="local_agreement", buffer_trimming_s=99.0)

    await collect(asr)
    first = asr.last_stats.summary()
    await collect(asr)

    assert asr.last_stats.summary() == first


async def test_wrong_sample_rate_is_rejected_in_both_policies(
    fake_whisper: type[FakeWhisperModel],
) -> None:
    async def bad_audio() -> AsyncIterator[AudioChunk]:
        yield AudioChunk(data=b"\x00" * 3200, sample_rate=8_000)

    for policy in ("greedy", "local_agreement"):
        asr = build(fake_whisper, policy=policy)
        with pytest.raises(ValueError, match="16000Hz mono"):
            async for _ in asr.stream(bad_audio()):
                pass


def test_build_asr_defaults_to_greedy(fake_whisper: type[FakeWhisperModel]) -> None:
    from nobody_stream.config import build_asr

    assert build_asr({"model": "fake"}).policy == "greedy"


def test_build_asr_reads_policy_from_config(fake_whisper: type[FakeWhisperModel]) -> None:
    from nobody_stream.config import build_asr

    asr = build_asr({"model": "fake", "policy": "local_agreement", "buffer_trimming_s": 8.0})

    assert (asr.policy, asr.buffer_trimming_s) == ("local_agreement", 8.0)


def test_shipped_cascade_configs_keep_the_current_behaviour() -> None:
    """기본값은 기존 동작이어야 한다. 정책 전환은 실험할 때 명시적으로 켠다."""
    import pathlib

    import yaml

    configs = pathlib.Path(__file__).resolve().parents[1] / "configs"
    for name in ("cascade.yaml", "cascade.local.yaml"):
        raw = yaml.safe_load((configs / name).read_text(encoding="utf-8"))
        assert raw["asr"]["policy"] == "greedy", name
