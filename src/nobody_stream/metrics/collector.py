"""Latency metrics for one voice-agent turn.

Edge(nobody-flux)/Server(nobody-stream) 공통 지표:

- vad_to_asr_partial : speech start → 첫 ASR partial
- asr_final          : speech end → ASR final
- llm_ttft           : LLM 요청 → 첫 token
- tts_ttfa           : TTS 첫 텍스트 입력 → 첫 audio chunk
- e2e_response       : user speech end → agent 첫 audio (voice-to-voice)
- rtf                : 처리 시간 / 생성된 오디오 길이
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nobody_stream.core.types import now


@dataclass
class TurnMetrics:
    """Timestamps for one exchange; latencies are derived, not stored."""

    speech_start: float | None = None
    speech_end: float | None = None
    asr_first_partial: float | None = None
    asr_final: float | None = None
    llm_request: float | None = None
    llm_first_token: float | None = None
    llm_last_token: float | None = None
    tts_first_text: float | None = None
    tts_first_audio: float | None = None
    tts_last_audio: float | None = None
    audio_duration: float = 0.0  # seconds of synthesized audio

    extra: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str, timestamp: float | None = None) -> None:
        value = now() if timestamp is None else timestamp
        if hasattr(self, name):
            setattr(self, name, value)
        else:
            self.extra[name] = value

    @staticmethod
    def _delta(start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return end - start

    def summary(self) -> dict[str, float]:
        """Derived latencies in seconds; missing timestamps are omitted."""
        candidates: dict[str, float | None] = {
            "vad_to_asr_partial": self._delta(self.speech_start, self.asr_first_partial),
            "asr_final": self._delta(self.speech_end, self.asr_final),
            "llm_ttft": self._delta(self.llm_request, self.llm_first_token),
            "tts_ttfa": self._delta(self.tts_first_text, self.tts_first_audio),
            "e2e_response": self._delta(self.speech_end, self.tts_first_audio),
        }
        processing = self._delta(self.speech_end, self.tts_last_audio)
        if processing is not None and self.audio_duration > 0:
            candidates["rtf"] = processing / self.audio_duration
        return {k: v for k, v in candidates.items() if v is not None}
