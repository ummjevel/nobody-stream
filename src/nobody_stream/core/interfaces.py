"""Streaming component interfaces shared with nobody-flux (Edge S2S).

두 레포가 의도적으로 같은 시그니처를 유지한다:

    class ASR:          async def stream(audio) -> AsyncIterator[TranscriptEvent]
    class LLM:          async def stream(messages) -> AsyncIterator[TokenEvent]
    class TTS:          async def stream(text) -> AsyncIterator[AudioChunk]
    class VoicePipeline: async def run(audio) -> AsyncIterator[AudioChunk]

덕분에 동일한 benchmark를 Edge/Server 양쪽에서 그대로 돌릴 수 있다.
E2E S2S 모델(예: Moshi, realtime API)은 내부 컴포넌트 없이 VoicePipeline만
구현하는 형태로 같은 벤치마크에 참여한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from nobody_stream.core.types import (
    AudioChunk,
    Message,
    TokenEvent,
    TranscriptEvent,
    TurnDecision,
    VADEvent,
)


class VAD(ABC):
    """Voice activity detection over an incoming audio stream."""

    @abstractmethod
    def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[VADEvent]: ...


class TurnDetector(ABC):
    """누적된 사용자 발화로 "말이 끝났는가"를 판정한다 (semantic endpointing).

    VAD와 역할이 다르다. VAD는 "소리가 났는가"라 barge-in 트리거로 쓰고,
    이쪽은 "턴을 커밋해도 되는가"만 답한다. 세션은 VAD의 SPEECH_END를
    판정 시점 후보로만 쓰고 커밋 여부는 여기에 묻는다.

    audio는 s16le mono PCM — AudioChunk.data를 그대로 이어붙인 것이다.
    (core가 numpy를 알 필요가 없도록 bytes로 받는다.)
    """

    @abstractmethod
    def predict(self, audio: bytes, sample_rate: int = 16_000) -> TurnDecision: ...


class ASR(ABC):
    """Streaming speech recognition: audio chunks in, partial/final transcripts out."""

    @abstractmethod
    def stream(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]: ...


class LLM(ABC):
    """Streaming text generation: chat messages in, token deltas out."""

    @abstractmethod
    def stream(self, messages: list[Message]) -> AsyncIterator[TokenEvent]: ...


class TTS(ABC):
    """Streaming synthesis: text (deltas) in, audio chunks out.

    구현체는 문장/청크 단위로 incremental synthesis를 지원해야
    TTFA(time-to-first-audio)를 낮출 수 있다.
    """

    @abstractmethod
    def stream(self, text: AsyncIterator[str]) -> AsyncIterator[AudioChunk]: ...


class VoicePipeline(ABC):
    """Audio in → audio out. Cascade와 E2E 모두 이 인터페이스로 감싼다."""

    @abstractmethod
    def run(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]: ...

    def truncate(self, spoken_text: str) -> None:  # noqa: B027 - 선택적 훅, 기본은 no-op
        """barge-in으로 턴이 잘렸을 때 실제 재생된 부분만 히스토리에 반영한다.

        세션 레이어가 `run()` task를 cancel한 뒤 호출한다. 히스토리를 들지 않는
        구현체(E2E 어댑터 등)는 구현하지 않아도 되므로 abstract가 아니다.
        """
