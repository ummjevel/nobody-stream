"""VAD 기반 turn-taking 세션 + barge-in (Phase 2).

docs/research 결론 #3: barge-in은 파이프라인 내부가 아니라 세션 레이어의 책임이다.
파이프라인은 "오디오 in → 오디오 out" 한 턴만 알면 되고, 언제 자르고 무엇을
히스토리에 남길지는 여기서 결정한다.

    사용자 발화 감지(SPEECH_START)
        → 에이전트가 말하는 중이면: 응답 task cancel + 미재생 오디오 flush
                                     + 실제 재생된 텍스트만 히스토리에 반영
    발화 종료(SPEECH_END)
        → 버퍼한 발화로 파이프라인 한 턴 실행 → 출력은 AudioQueue로

VAD가 발화 시작을 알아채기까지 수백 ms가 걸리므로, 그 앞부분을 놓치지 않도록
pre-roll 버퍼(기본 500ms)를 유지했다가 ASR 입력 앞에 붙인다.

입력 버퍼링은 반드시 VAD 이벤트 처리와 같은 task에서 해야 한다. 별도 task로
분리하면 "이 청크가 발화에 속하는가" 판단이 이벤트 처리보다 앞서 달려나가
파일처럼 한꺼번에 들어오는 입력에서 발화 경계가 어긋난다.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Callable
from enum import Enum
from typing import Any

from nobody_stream.core.interfaces import VAD, VoicePipeline
from nobody_stream.core.types import AudioChunk, VADEventType, now
from nobody_stream.serving.audio_queue import AudioQueue


class SessionState(Enum):
    LISTENING = "listening"
    RESPONDING = "responding"


class VoiceSession:
    def __init__(
        self,
        pipeline: VoicePipeline,
        vad: VAD,
        preroll_ms: int = 500,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """on_event: 턴 경계/중단을 전송 계층에 알리는 훅.

        WebSocket이든 다른 무엇이든 세션이 전송 방식을 알 필요가 없도록
        평범한 dict만 넘긴다. 콜백은 논블로킹이어야 한다 (큐에 넣는 정도).
        """
        self.pipeline = pipeline
        self.vad = vad
        self.preroll_ms = preroll_ms
        self.on_event = on_event
        self.queue = AudioQueue()
        self.state = SessionState.LISTENING
        self.turns = 0
        self.barge_ins = 0

        self._speech: list[AudioChunk] = []
        self._preroll: deque[AudioChunk] = deque()
        self._preroll_ms_held = 0.0
        self._collecting = False
        self._response: asyncio.Task[None] | None = None
        # VAD가 알려준 발화 경계. 파이프라인은 자기 힘으로 알 수 없으므로
        # 턴이 시작되면 TurnMetrics에 심어준다 (e2e_response 계산의 기준점).
        self._speech_start_at: float | None = None
        self._speech_end_at: float | None = None

    async def run(self, audio_in: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        """사용자 오디오를 계속 받으며 에이전트 오디오를 흘려보낸다."""
        driver = asyncio.create_task(self._drive(audio_in))
        try:
            while (chunk := await self.queue.get()) is not None:
                yield chunk
        finally:
            driver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await driver

    async def _drive(self, audio_in: AsyncIterator[AudioChunk]) -> None:
        try:
            async for event in self.vad.stream(self._vad_source(audio_in)):
                if event.type is VADEventType.SPEECH_START:
                    await self._on_speech_start(event.timestamp)
                else:
                    await self._on_speech_end(event.timestamp)

            # 입력이 speech_end 없이 끝났으면(파일 fixture 등) 남은 발화로 한 턴
            if self._collecting and self._speech:
                await self._on_speech_end(now())
            if self._response is not None:
                await self._response
        finally:
            # 소비자가 중간에 빠져나가면 진행 중인 응답도 정리한다 (task 누수 방지)
            if self._response is not None and not self._response.done():
                self._response.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._response
            self.queue.close()

    async def _vad_source(self, audio_in: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        """VAD에 청크를 넘기기 직전에 발화/pre-roll 버퍼에 기록한다.

        기록과 이벤트 처리가 같은 task에서 번갈아 일어나므로, N번째 청크는
        N-1번째까지의 이벤트가 모두 반영된 상태에서 분류된다.
        """
        async for chunk in audio_in:
            if self._collecting:
                self._speech.append(chunk)
            else:
                self._hold_preroll(chunk)
            yield chunk

    def _hold_preroll(self, chunk: AudioChunk) -> None:
        self._preroll.append(chunk)
        self._preroll_ms_held += chunk.duration * 1000
        while self._preroll_ms_held > self.preroll_ms and len(self._preroll) > 1:
            self._preroll_ms_held -= self._preroll.popleft().duration * 1000

    async def _on_speech_start(self, at: float) -> None:
        if self.state is SessionState.RESPONDING:
            await self._barge_in()
        self._speech_start_at = at
        self._speech = list(self._preroll)
        self._preroll.clear()
        self._preroll_ms_held = 0.0
        self._collecting = True

    async def _on_speech_end(self, at: float) -> None:
        self._collecting = False
        if not self._speech:
            return
        self._speech_end_at = at
        turn_audio, self._speech = self._speech, []
        self.queue.reset_turn()
        self.state = SessionState.RESPONDING
        self.turns += 1
        self._emit(
            {
                "type": "turn_start",
                "turn": self.turns,
                "speech_duration_s": round(sum(c.duration for c in turn_audio), 3),
            }
        )
        self._response = asyncio.create_task(self._respond(turn_audio))

    async def _respond(self, turn_audio: list[AudioChunk]) -> None:
        async def source() -> AsyncIterator[AudioChunk]:
            for chunk in turn_audio:
                yield chunk

        seeded = False
        try:
            async for out in self.pipeline.run(source()):
                if not seeded:
                    # run()이 실제로 시작된 뒤에야 last_turn이 존재한다
                    seeded = True
                    self._seed_speech_boundaries()
                self.queue.put(out)
        except asyncio.CancelledError:
            # barge-in으로 잘린 경우. 중단 이벤트는 _barge_in이 낸다.
            raise
        else:
            self._emit({"type": "turn_end", "turn": self.turns, **self._turn_report()})
        finally:
            self.queue.end_turn()
            self.state = SessionState.LISTENING

    def _seed_speech_boundaries(self) -> None:
        """VAD가 관측한 발화 시작/종료를 파이프라인 지표에 넣는다.

        파이프라인은 오디오 스트림만 받으므로 "사용자가 언제 말을 멈췄는지"를
        모른다. 이걸 넣어줘야 asr_final과 e2e_response(voice-to-voice)가
        계산된다 — 벤치마크의 핵심 지표다.
        """
        metrics = getattr(self.pipeline, "last_turn", None)
        if metrics is None:
            return
        if metrics.speech_start is None and self._speech_start_at is not None:
            metrics.mark("speech_start", self._speech_start_at)
        if metrics.speech_end is None and self._speech_end_at is not None:
            metrics.mark("speech_end", self._speech_end_at)

    def _turn_report(self) -> dict[str, Any]:
        metrics = getattr(self.pipeline, "last_turn", None)
        report: dict[str, Any] = {"played_duration_s": round(self.queue.played_duration, 3)}
        if metrics is not None:
            report["latency_s"] = {k: round(v, 3) for k, v in metrics.summary().items()}
        return report

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    async def _barge_in(self) -> None:
        response, self._response = self._response, None
        if response is not None and not response.done():
            response.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await response
        dropped = self.queue.flush()
        spoken = self.queue.played_text
        self.pipeline.truncate(spoken)
        self.barge_ins += 1
        self.state = SessionState.LISTENING
        self._emit(
            {
                "type": "barge_in",
                "turn": self.turns,
                "spoken_text": spoken,
                "dropped_chunks": dropped,
                **self._turn_report(),
            }
        )
