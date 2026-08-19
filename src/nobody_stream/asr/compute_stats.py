"""ASR 연산량 계측 (실험 헌장 D 후보의 대체 채택 기준).

헌장이 요구하는 지표는 "전사 호출 횟수 × 오디오 길이"다. 누적 재전사(greedy)는
발화가 길어질수록 호출마다 넘기는 오디오가 같이 늘어 O(n^2)가 되므로,
호출 횟수만으로는 비용이 드러나지 않는다. 그래서 두 축을 같이 센다.

주의: faster-whisper(=whisper)는 mel 입력을 30초로 패딩하므로 encoder 비용은
버퍼 길이와 무관하게 호출당 거의 일정하다. 즉 실제 GPU 시간은
`decoded_audio_s`보다 `transcribe_calls`에 더 붙어 있다. 헌장 지표는
`decoded_audio_s`이지만, 판정할 때 두 값을 같이 보라고 둘 다 남긴다.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ASRComputeStats:
    """발화 1건 동안의 ASR 연산량 누적치."""

    transcribe_calls: int = 0
    decoded_audio_s: float = 0.0  # 전사 호출마다 모델에 넘긴 오디오 길이의 합
    utterance_audio_s: float = 0.0  # 입력 발화 자체의 길이

    def record_input(self, audio_s: float) -> None:
        self.utterance_audio_s += audio_s

    def record_transcribe(self, audio_s: float) -> None:
        self.transcribe_calls += 1
        self.decoded_audio_s += audio_s

    @property
    def decode_ratio(self) -> float:
        """발화 길이 대비 총 디코딩 길이. 1.0이면 발화를 딱 한 번 훑은 셈이다."""
        if self.utterance_audio_s <= 0:
            return 0.0
        return self.decoded_audio_s / self.utterance_audio_s

    def summary(self) -> dict[str, float]:
        return {
            "transcribe_calls": float(self.transcribe_calls),
            "decoded_audio_s": round(self.decoded_audio_s, 3),
            "utterance_audio_s": round(self.utterance_audio_s, 3),
            "decode_ratio": round(self.decode_ratio, 3),
        }
