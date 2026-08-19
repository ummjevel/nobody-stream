"""WebSocket 실시간 음성 엔드포인트 (Phase 2).

    python -m nobody_stream.serving.app --config configs/cascade.local.yaml

무거운 모델(ASR/TTS/VAD)은 프로세스 전체에서 **공유**하고, 세션마다 새로 만드는
것은 대화 히스토리와 지표를 들고 있는 파이프라인 객체와 `VoiceSession`뿐이다.
세션마다 모델을 로드하면 동시성 실험 자체가 불가능해진다.

프레임 규약은 `serving/protocol.py` 참고.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

# 이 모듈 자체가 [serving] extra 전용이다. serving/__init__이 lazy import 하므로
# 여기서 최상단 import 해도 패키지 기본 사용에는 영향이 없다.
# (지역 import로 두면 `from __future__ import annotations` 탓에 FastAPI가
#  WebSocket 타입을 해석하지 못해 쿼리 파라미터로 오인한다)
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from nobody_stream.core.interfaces import VAD, TurnDetector, VoicePipeline
from nobody_stream.core.types import AudioChunk
from nobody_stream.serving.protocol import (
    DEFAULT_INPUT_SAMPLE_RATE,
    DEFAULT_OUTPUT_SAMPLE_RATE,
    error_event,
    is_stop,
    ready_event,
    session_end_event,
)
from nobody_stream.serving.session import VoiceSession

logger = logging.getLogger(__name__)


def create_app(
    build_session_pipeline: Callable[[], VoicePipeline],
    vad: VAD,
    input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE,
    output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE,
    turn_detector: TurnDetector | None = None,
    turn_grace_ms: int = 2000,
) -> FastAPI:
    app = FastAPI(title="nobody-stream", version="0.1.0")
    app.state.sessions = 0

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "active_sessions": app.state.sessions}

    @app.websocket("/ws")
    async def voice(websocket: WebSocket) -> None:
        await websocket.accept()
        app.state.sessions += 1
        try:
            await _serve_session(
                websocket,
                build_session_pipeline(),
                vad,
                input_sample_rate,
                output_sample_rate,
                turn_detector,
                turn_grace_ms,
            )
        finally:
            app.state.sessions -= 1

    return app


async def _serve_session(
    websocket: WebSocket,
    pipeline: VoicePipeline,
    vad: VAD,
    input_sample_rate: int,
    output_sample_rate: int,
    turn_detector: TurnDetector | None = None,
    turn_grace_ms: int = 2000,
) -> None:
    incoming: asyncio.Queue[AudioChunk | None] = asyncio.Queue()
    # 오디오와 이벤트를 한 큐로 직렬화한다. WebSocket send를 여러 task에서 동시에
    # 호출하면 프레임이 섞이고, 큐를 나누면 "말하는 중" 이벤트가 해당 오디오보다
    # 늦게 도착할 수 있다.
    outgoing: asyncio.Queue[bytes | dict[str, Any] | None] = asyncio.Queue()

    session = VoiceSession(
        pipeline=pipeline,
        vad=vad,
        on_event=outgoing.put_nowait,
        turn_detector=turn_detector,  # None이면 기존 침묵 임계값 정책
        turn_grace_ms=turn_grace_ms,
    )

    async def receive() -> None:
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    return
                if (data := message.get("bytes")) is not None:
                    incoming.put_nowait(AudioChunk(data=data, sample_rate=input_sample_rate))
                elif (text := message.get("text")) is not None:
                    with contextlib.suppress(json.JSONDecodeError):
                        if is_stop(json.loads(text)):
                            return
        finally:
            incoming.put_nowait(None)  # 입력 종료 → 세션이 남은 턴을 마무리한다

    async def send() -> None:
        while (item := await outgoing.get()) is not None:
            try:
                if isinstance(item, bytes):
                    await websocket.send_bytes(item)
                else:
                    await websocket.send_json(item)
            except Exception:  # noqa: BLE001 - 끊긴 소켓에 쓰는 건 정상 종료 경로다
                return

    async def audio_in() -> AsyncIterator[AudioChunk]:
        while (chunk := await incoming.get()) is not None:
            yield chunk

    receiver = asyncio.create_task(receive())
    sender = asyncio.create_task(send())
    try:
        outgoing.put_nowait(ready_event(input_sample_rate, output_sample_rate))
        declared_rate_checked = False
        async for chunk in session.run(audio_in()):
            if not declared_rate_checked:
                declared_rate_checked = True
                if chunk.sample_rate != output_sample_rate:
                    # 클라이언트는 ready의 값으로 재생하므로 조용히 넘기면 안 된다
                    outgoing.put_nowait(
                        error_event(
                            f"output_sample_rate mismatch: declared {output_sample_rate}, "
                            f"pipeline produced {chunk.sample_rate}"
                        )
                    )
            outgoing.put_nowait(chunk.data)
        outgoing.put_nowait(session_end_event(session.turns, session.barge_ins))
    except WebSocketDisconnect:
        logger.info("client disconnected mid-session")
    except Exception as exc:  # noqa: BLE001 - 세션 하나가 죽어도 서버는 살아야 한다
        logger.exception("session failed")
        outgoing.put_nowait(error_event(str(exc)))
    finally:
        outgoing.put_nowait(None)  # 큐를 다 비운 뒤 sender가 종료된다
        with contextlib.suppress(asyncio.CancelledError):
            await sender
        receiver.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await receiver


def main() -> None:
    from nobody_stream.config import (
        build_asr,
        build_llm,
        build_tts,
        build_turn_detector,
        build_vad,
        load_config,
        turn_grace_ms,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cascade.yaml")
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - 실험용 서버
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level.upper())
    config = load_config(args.config)
    if config.get("pipeline", "cascade") != "cascade":
        raise SystemExit("현재 WebSocket 서버는 cascade 구성만 지원합니다 (E2E는 Phase 3)")

    logger.info("loading shared models...")
    asr, llm, tts = build_asr(config["asr"]), build_llm(config["llm"]), build_tts(config["tts"])
    vad = build_vad(config)
    detector = build_turn_detector(config)
    if detector is not None:
        logger.info("semantic endpointing enabled: %s", type(detector).__name__)

    from nobody_stream.pipeline import CascadePipeline

    def build_session_pipeline() -> VoicePipeline:
        # 모델은 공유하고 히스토리/지표만 세션별로 새로 만든다
        return CascadePipeline(asr=asr, llm=llm, tts=tts)

    audio_cfg = config.get("audio", {})
    app = create_app(
        build_session_pipeline=build_session_pipeline,
        vad=vad,
        input_sample_rate=audio_cfg.get("input_sample_rate", DEFAULT_INPUT_SAMPLE_RATE),
        output_sample_rate=config["tts"].get("sample_rate", DEFAULT_OUTPUT_SAMPLE_RATE),
        turn_detector=detector,
        turn_grace_ms=turn_grace_ms(config),
    )

    import uvicorn

    logger.info("serving on ws://%s:%s/ws", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
