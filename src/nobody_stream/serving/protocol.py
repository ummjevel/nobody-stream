"""WebSocket 와이어 프로토콜 정의.

전송 계층을 WebRTC 등으로 갈아끼울 때 이 파일이 "무엇을 주고받기로 했는가"의
단일 기준이 되도록 프레임 해석 규칙을 여기에 모았다.
(전송 계층 선택 근거는 docs/architecture.md 참고)

클라이언트 → 서버
    binary : 사용자 마이크 PCM (s16le, mono, `input_sample_rate`)
    text   : {"type": "stop"}  — 입력 종료, 진행 중인 턴은 끝까지 처리

서버 → 클라이언트
    binary : 에이전트 음성 PCM (s16le, mono, `output_sample_rate`)
    text   : {"type": "ready", "input_sample_rate":…, "output_sample_rate":…}
             {"type": "turn_start", "turn":…, "speech_duration_s":…}
             {"type": "barge_in",  "turn":…, "spoken_text":…, "latency_s": {...}}
             {"type": "turn_end",  "turn":…, "latency_s": {...}}
             {"type": "session_end", "turns":…, "barge_ins":…}
             {"type": "error", "message":…}

오디오를 바이너리로 보내는 이유: base64는 33% 부풀고 인코딩/디코딩 비용이
턴마다 붙는다. 제어 신호만 JSON 텍스트 프레임으로 분리한다.
"""

from __future__ import annotations

from typing import Any

DEFAULT_INPUT_SAMPLE_RATE = 16_000
DEFAULT_OUTPUT_SAMPLE_RATE = 24_000


def ready_event(input_sample_rate: int, output_sample_rate: int) -> dict[str, Any]:
    return {
        "type": "ready",
        "input_sample_rate": input_sample_rate,
        "output_sample_rate": output_sample_rate,
        "encoding": "pcm_s16le",
        "channels": 1,
    }


def session_end_event(turns: int, barge_ins: int) -> dict[str, Any]:
    return {"type": "session_end", "turns": turns, "barge_ins": barge_ins}


def error_event(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}


def is_stop(message: dict[str, Any]) -> bool:
    return message.get("type") == "stop"
