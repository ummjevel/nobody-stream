"""WebSocket 엔드포인트: 모델 없이 프로토콜 배선을 검증한다.

바이너리=오디오 / 텍스트=이벤트 분리, 이벤트와 오디오의 순서, stop 처리,
그리고 선언한 output_sample_rate와 실제 출력이 어긋날 때의 경고까지.
"""

from __future__ import annotations

import pytest
from fakes import CHUNK_BYTES, CHUNKS_PER_SENTENCE, FULL_TEXT, ScriptedVAD, TrackingPipeline

from nobody_stream.core.types import VADEventType

pytest.importorskip("fastapi", reason="serving extra 필요")

from fastapi.testclient import TestClient  # noqa: E402

from nobody_stream.serving.app import create_app  # noqa: E402

SCRIPT = {0: VADEventType.SPEECH_START, 2: VADEventType.SPEECH_END}


def _client(output_sample_rate: int = 24_000, tts_sample_rate: int = 24_000) -> tuple:
    pipeline = TrackingPipeline(tts_sample_rate=tts_sample_rate)
    app = create_app(
        build_session_pipeline=lambda: pipeline,
        vad=ScriptedVAD(SCRIPT),
        input_sample_rate=16_000,
        output_sample_rate=output_sample_rate,
    )
    return TestClient(app), pipeline


def _drain(ws) -> tuple[list[dict], bytearray]:
    events: list[dict] = []
    audio = bytearray()
    while True:
        message = ws.receive()
        if message["type"] == "websocket.close":
            break
        if (data := message.get("bytes")) is not None:
            audio.extend(data)
        elif (text := message.get("text")) is not None:
            import json

            event = json.loads(text)
            events.append(event)
            if event["type"] == "session_end":
                break
    return events, audio


def test_full_turn_over_websocket() -> None:
    client, pipeline = _client()

    with client.websocket_connect("/ws") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["input_sample_rate"] == 16_000
        assert ready["encoding"] == "pcm_s16le"

        for _ in range(3):
            ws.send_bytes(CHUNK_BYTES)
        ws.send_json({"type": "stop"})

        events, audio = _drain(ws)

    kinds = [e["type"] for e in events]
    assert kinds == ["turn_start", "turn_end", "session_end"]
    assert "llm_ttft" in events[1]["latency_s"]
    assert events[-1]["turns"] == 1 and events[-1]["barge_ins"] == 0
    # 3문장 × 문장당 2청크
    assert len(audio) == len(CHUNK_BYTES) * 3 * CHUNKS_PER_SENTENCE
    assert [m.content for m in pipeline.history][-1] == FULL_TEXT


def test_client_disconnect_does_not_kill_server() -> None:
    client, _ = _client()

    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(CHUNK_BYTES)
        # 턴이 끝나기 전에 나가버린다

    # 서버는 살아 있고 다음 세션을 받는다
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "ready"


def test_sample_rate_mismatch_is_reported() -> None:
    # 설정은 24kHz라고 했는데 파이프라인이 16kHz를 내보내는 상황
    client, _ = _client(output_sample_rate=24_000, tts_sample_rate=16_000)

    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # ready
        for _ in range(3):
            ws.send_bytes(CHUNK_BYTES)
        ws.send_json({"type": "stop"})
        events, _audio = _drain(ws)

    errors = [e for e in events if e["type"] == "error"]
    assert errors and "output_sample_rate mismatch" in errors[0]["message"]


def test_health_reports_active_sessions() -> None:
    client, _ = _client()

    assert client.get("/health").json() == {"status": "ok", "active_sessions": 0}
