"""Shared data types for the streaming voice pipeline.

nobody-flux(Edge)와 동일한 개념 모델을 유지한다: 모든 컴포넌트는
async iterator 기반 스트림으로 연결되고, 이벤트에는 latency 계산을 위한
단조 증가 타임스탬프(perf_counter 기준)가 붙는다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

Role = Literal["system", "user", "assistant"]


def now() -> float:
    """Monotonic timestamp (seconds) used for all latency math."""
    return time.perf_counter()


@dataclass(slots=True)
class AudioChunk:
    """PCM audio frame flowing in or out of the pipeline."""

    data: bytes
    sample_rate: int = 16_000
    channels: int = 1
    sample_width: int = 2  # bytes per sample (s16le)
    timestamp: float = field(default_factory=now)
    # 이 오디오가 대응하는 텍스트(보통 문장 단위). barge-in 시 "실제 재생된
    # 만큼만 히스토리에 남기기" 위해 TTS 구현체가 채운다.
    text: str | None = None

    @property
    def duration(self) -> float:
        frames = len(self.data) / (self.sample_width * self.channels)
        return frames / self.sample_rate


@dataclass(slots=True)
class Message:
    role: Role
    content: str


class VADEventType(Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(slots=True)
class VADEvent:
    type: VADEventType
    timestamp: float = field(default_factory=now)


@dataclass(slots=True)
class TurnDecision:
    """semantic endpointing 판정 결과 (턴을 커밋해도 되는가).

    probability는 "발화가 완결됐을 확률". complete는 구현체가 자기 임계값으로
    이미 판정한 값이라, 세션은 확률을 몰라도 동작한다. inference_ms는 헌장의
    비용 게이트(CPU p95 <= 50ms)를 그대로 재기 위해 판정마다 들고 다닌다.
    """

    complete: bool
    probability: float
    inference_ms: float = 0.0
    audio_duration: float = 0.0
    timestamp: float = field(default_factory=now)


@dataclass(slots=True)
class TranscriptEvent:
    """Partial or final ASR hypothesis."""

    text: str
    is_final: bool
    timestamp: float = field(default_factory=now)


@dataclass(slots=True)
class TokenEvent:
    """One streamed LLM token (or text delta)."""

    text: str
    timestamp: float = field(default_factory=now)


@dataclass(slots=True)
class PipelineResult:
    """Summary of one user-turn → agent-turn exchange."""

    user_text: str
    agent_text: str
    audio_duration: float  # seconds of synthesized audio
    metrics: dict[str, float] = field(default_factory=dict)
