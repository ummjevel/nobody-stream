"""semantic endpointing 통합 로직 검증 (ONNX 모델은 mock).

여기서 확인하려는 건 모델 품질이 아니라 **세션이 판정을 어떻게 쓰는가**다:

- 미완결 판정이면 커밋하지 않고 계속 모으는가
- 이어 말하면 같은 턴으로 흡수하는가 (턴이 쪼개지지 않는가)
- 계속 미완결이라고 우겨도 grace 상한에서 끊는가
- turn_detector가 없으면 기존 침묵 정책 그대로인가 (기준선 회귀 방지)

모델 품질은 `benchmarks/run_turn_policy_eval.py` + `fixtures/turn` 쪽 일이다.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fakes import ScriptedVAD, TrackingPipeline, audio_chunk

from nobody_stream.core.interfaces import TurnDetector
from nobody_stream.core.types import AudioChunk, TurnDecision, VADEventType
from nobody_stream.serving import VoiceSession

# 청크 하나 = 100ms. 0~1은 발화, 2에서 끊기고, 4에서 다시 말한다.
PAUSE_SCRIPT = {
    0: VADEventType.SPEECH_START,
    2: VADEventType.SPEECH_END,
    4: VADEventType.SPEECH_START,
    7: VADEventType.SPEECH_END,
}


class ScriptedDetector(TurnDetector):
    """호출 순서대로 정해둔 답을 돌려주는 가짜 모델. 넘겨받은 오디오도 기록한다."""

    def __init__(self, *verdicts: bool) -> None:
        self.verdicts = list(verdicts)
        self.seen: list[bytes] = []

    def predict(self, audio: bytes, sample_rate: int = 16_000) -> TurnDecision:
        self.seen.append(audio)
        complete = self.verdicts.pop(0) if self.verdicts else True
        return TurnDecision(
            complete=complete, probability=0.9 if complete else 0.1, inference_ms=1.0
        )


async def source(count: int) -> AsyncIterator[AudioChunk]:
    for _ in range(count):
        yield audio_chunk()


def events_of(collected: list[dict], kind: str) -> list[dict]:
    return [e for e in collected if e["type"] == kind]


async def test_incomplete_verdict_merges_the_pause_into_one_turn() -> None:
    """미완결 → 이어 말함: 턴이 하나여야 하고, 두 번째 판정은 발화 전체를 봐야 한다."""
    collected: list[dict] = []
    detector = ScriptedDetector(False, True)
    session = VoiceSession(
        pipeline=TrackingPipeline(),
        vad=ScriptedVAD(PAUSE_SCRIPT),
        on_event=collected.append,
        turn_detector=detector,
        turn_grace_ms=10_000,  # 이 테스트에서는 grace가 끼어들면 안 된다
    )

    [chunk async for chunk in session.run(source(9))]

    assert session.turns == 1, "미완결 판정인데 턴이 쪼개졌다"
    assert len(events_of(collected, "turn_hold")) == 1
    assert len(events_of(collected, "turn_resume")) == 1
    assert len(detector.seen) == 2
    # 두 번째 판정은 침묵 구간까지 포함해 더 긴 오디오를 봐야 한다
    assert len(detector.seen[1]) > len(detector.seen[0])
    assert detector.seen[1].startswith(detector.seen[0])


async def test_complete_verdict_commits_immediately() -> None:
    collected: list[dict] = []
    detector = ScriptedDetector(True)
    session = VoiceSession(
        pipeline=TrackingPipeline(),
        vad=ScriptedVAD({0: VADEventType.SPEECH_START, 2: VADEventType.SPEECH_END}),
        on_event=collected.append,
        turn_detector=detector,
    )

    [chunk async for chunk in session.run(source(3))]

    assert session.turns == 1
    assert not events_of(collected, "turn_hold")
    start = events_of(collected, "turn_start")[0]
    assert start["probability"] == 0.9
    assert "holds" not in start


async def test_grace_timeout_commits_even_when_model_keeps_holding() -> None:
    """모델이 계속 '안 끝났다'고 해도 상한에서 끊는다 (턴이 영영 안 닫히는 것 방지)."""
    collected: list[dict] = []
    detector = ScriptedDetector(False, False, False)
    session = VoiceSession(
        pipeline=TrackingPipeline(),
        vad=ScriptedVAD({0: VADEventType.SPEECH_START, 1: VADEventType.SPEECH_END}),
        on_event=collected.append,
        turn_detector=detector,
        turn_grace_ms=30,
    )

    async def slow_source() -> AsyncIterator[AudioChunk]:
        yield audio_chunk()
        yield audio_chunk()
        await asyncio.sleep(0.15)  # grace(30ms)가 만료될 시간을 준다
        yield audio_chunk()

    [chunk async for chunk in session.run(slow_source())]

    assert session.turns == 1
    start = events_of(collected, "turn_start")[0]
    assert start["holds"] == 1


async def test_detector_none_keeps_the_silence_policy() -> None:
    """기준선 회귀 방지: 감지기가 없으면 침묵 경계마다 턴이 끊긴다."""
    collected: list[dict] = []
    session = VoiceSession(
        pipeline=TrackingPipeline(),
        vad=ScriptedVAD(PAUSE_SCRIPT),
        on_event=collected.append,
    )

    [chunk async for chunk in session.run(source(9))]

    assert session.turns == 2  # 같은 발화가 침묵에서 두 턴으로 쪼개진다
    assert not events_of(collected, "turn_hold")
    assert not events_of(collected, "turn_resume")


async def test_end_of_input_commits_a_held_turn() -> None:
    """유예 중에 입력이 끊기면(파일 fixture/연결 종료) 그대로 커밋한다."""
    detector = ScriptedDetector(False)
    session = VoiceSession(
        pipeline=TrackingPipeline(),
        vad=ScriptedVAD({0: VADEventType.SPEECH_START, 1: VADEventType.SPEECH_END}),
        turn_detector=detector,
        turn_grace_ms=10_000,
    )

    [chunk async for chunk in session.run(source(2))]

    assert session.turns == 1


async def test_barge_in_still_uses_vad_not_the_detector() -> None:
    """끼어들기는 semantic 판정을 기다리지 않는다 — 반응성이 우선이다."""
    pipeline = TrackingPipeline()
    detector = ScriptedDetector(True, True)
    played = asyncio.Event()
    session = VoiceSession(
        pipeline=pipeline,
        vad=ScriptedVAD(
            {0: VADEventType.SPEECH_START, 1: VADEventType.SPEECH_END, 2: VADEventType.SPEECH_START}
        ),
        turn_detector=detector,
    )

    async def interrupting() -> AsyncIterator[AudioChunk]:
        yield audio_chunk()
        yield audio_chunk()
        await played.wait()
        yield audio_chunk()

    out = []
    async for chunk in session.run(interrupting()):
        out.append(chunk)
        if len(out) == 2:
            played.set()
    await pipeline.truncated.wait()

    assert session.barge_ins == 1
    # 끼어들기 판정에는 모델을 부르지 않는다 (턴 커밋 시점에만 부른다)
    assert len(detector.seen) <= 2
