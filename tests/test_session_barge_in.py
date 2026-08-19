"""VoiceSession turn-taking과 barge-in 검증.

fake 컴포넌트 + 실제 CascadePipeline을 조합해, 중단 시 "실제 재생된 문장까지만"
히스토리에 남는지를 확인한다.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fakes import (
    CHUNKS_PER_SENTENCE,
    FULL_TEXT,
    USER_TEXT,
    ScriptedVAD,
    TrackingPipeline,
    audio_chunk,
)

from nobody_stream.core.types import AudioChunk, VADEventType
from nobody_stream.serving import SessionState, VoiceSession

TURN_SCRIPT = {0: VADEventType.SPEECH_START, 2: VADEventType.SPEECH_END}
BARGE_IN_SCRIPT = {
    0: VADEventType.SPEECH_START,
    1: VADEventType.SPEECH_END,
    2: VADEventType.SPEECH_START,  # 에이전트가 말하는 중에 끼어들기
}


async def test_full_turn_without_interruption() -> None:
    pipeline = TrackingPipeline()
    session = VoiceSession(pipeline=pipeline, vad=ScriptedVAD(TURN_SCRIPT))

    async def source() -> AsyncIterator[AudioChunk]:
        for _ in range(3):
            yield audio_chunk()

    out = [chunk async for chunk in session.run(source())]

    assert len(out) == 3 * CHUNKS_PER_SENTENCE  # 3문장 × 문장당 청크
    assert session.turns == 1
    assert session.barge_ins == 0
    assert session.state is SessionState.LISTENING
    assert [m.content for m in pipeline.history] == [USER_TEXT, FULL_TEXT]


async def test_barge_in_keeps_only_played_sentence_in_history() -> None:
    pipeline = TrackingPipeline()
    played_two = asyncio.Event()
    session = VoiceSession(pipeline=pipeline, vad=ScriptedVAD(BARGE_IN_SCRIPT))

    async def source() -> AsyncIterator[AudioChunk]:
        yield audio_chunk()
        yield audio_chunk()
        await played_two.wait()
        yield audio_chunk()

    out: list[AudioChunk] = []
    async for chunk in session.run(source()):
        out.append(chunk)
        if len(out) == CHUNKS_PER_SENTENCE:
            # 첫 문장까지만 들은 상태에서 끼어들고, 중단이 끝날 때까지 소비를 멈춘다
            played_two.set()
            await pipeline.truncated.wait()

    assert session.barge_ins == 1
    assert pipeline.spoken == "첫 문장."
    assert session.turns == 2  # 끼어든 뒤 새 턴이 한 번 더
    assert [m.content for m in pipeline.history] == [
        USER_TEXT,
        "첫 문장.",  # 잘린 턴: 실제 재생된 문장만
        USER_TEXT,
        FULL_TEXT,
    ]
    # 재생되지 못한 나머지 문장은 버려졌다
    assert len(out) == CHUNKS_PER_SENTENCE + 3 * CHUNKS_PER_SENTENCE


async def test_events_report_turn_boundaries_and_barge_in() -> None:
    pipeline = TrackingPipeline()
    played_two = asyncio.Event()
    events: list[dict] = []
    session = VoiceSession(
        pipeline=pipeline, vad=ScriptedVAD(BARGE_IN_SCRIPT), on_event=events.append
    )

    async def source() -> AsyncIterator[AudioChunk]:
        yield audio_chunk()
        yield audio_chunk()
        await played_two.wait()
        yield audio_chunk()

    out: list[AudioChunk] = []
    async for chunk in session.run(source()):
        out.append(chunk)
        if len(out) == CHUNKS_PER_SENTENCE:
            played_two.set()
            await pipeline.truncated.wait()

    kinds = [e["type"] for e in events]
    # 1턴 시작 → 중단 → 2턴 시작 → 정상 종료. 잘린 턴은 turn_end를 내지 않는다.
    assert kinds == ["turn_start", "barge_in", "turn_start", "turn_end"]

    barge = events[1]
    assert barge["spoken_text"] == "첫 문장."
    # 실제 버려진 개수는 취소가 얼마나 빨랐냐에 달려 타이밍 의존적이다.
    # (flush 계수 자체는 test_audio_queue에서 결정적으로 검증)
    assert barge["dropped_chunks"] >= 0
    assert "llm_ttft" in barge["latency_s"]
    assert events[-1]["turn"] == 2

    # VAD가 아는 발화 경계가 파이프라인 지표에 반영돼야 voice-to-voice가 나온다
    turn_end = events[-1]
    assert "e2e_response" in turn_end["latency_s"]
    assert "asr_final" in turn_end["latency_s"]
    assert turn_end["latency_s"]["e2e_response"] >= 0


async def test_barge_in_before_any_audio_leaves_no_assistant_turn() -> None:
    pipeline = TrackingPipeline()
    session = VoiceSession(pipeline=pipeline, vad=ScriptedVAD(BARGE_IN_SCRIPT))

    async def source() -> AsyncIterator[AudioChunk]:
        yield audio_chunk()
        yield audio_chunk()
        yield audio_chunk()  # 첫 오디오가 나가기 전에 곧바로 끼어든다

    out = [chunk async for chunk in session.run(source())]

    assert session.barge_ins == 1
    assert pipeline.spoken == ""
    # 들린 게 없으면 잘린 턴은 assistant 메시지를 남기지 않는다.
    # (중단이 얼마나 빨랐냐에 따라 user 메시지는 남을 수도 있다)
    assistant_texts = [m.content for m in pipeline.history if m.role == "assistant"]
    assert assistant_texts == [FULL_TEXT]
    assert len(out) == 3 * CHUNKS_PER_SENTENCE
