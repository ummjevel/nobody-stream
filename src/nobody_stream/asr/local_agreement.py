"""LocalAgreement-2 스트리밍 정책 — 모델에 의존하지 않는 순수 로직.

ufal/whisper_streaming(MIT)의 `HypothesisBuffer` / `OnlineASRProcessor` 접근을
이 레포의 청크 스트림에 맞춰 옮긴 것이다. 핵심은 두 가지다.

1. **확정(commit)**: 연속된 두 가설의 최장 공통 접두사만 확정한다. 두 번 연속
   같게 나온 단어는 뒤에 오디오가 더 붙어도 잘 안 바뀐다는 경험적 관찰이 근거다.
   확정된 접두사는 다시 바꾸지 않으므로 partial이 흔들리지 않는다.
2. **버퍼 절단(trim)**: 확정된 지점까지 오디오 버퍼를 잘라내고 그 시각을
   `buffer_time_offset`으로 기억한다. 다음 전사는 남은 꼬리만 돌면 되므로
   누적 재전사의 O(n^2)가 사라진다.

whisper는 true-streaming이 아니라 매번 "현재 버퍼 기준 상대 시간"으로
타임스탬프를 뱉는다. 여기에 offset을 더해 절대 시간으로 되돌리는 지점이
이 파일에서 유일하게 미묘한 부분이고, 트리밍 버그는 전부 여기서 나온다.

트레이드오프:

- 첫 partial이 늦어진다. 확정에는 가설이 두 번 필요하므로 최소 2주기를 기다린다
  (`vad_to_asr_partial` 악화). 대신 partial이 뒤집히지 않는다.
- 절단 임계값(`buffer_trimming_s`)을 낮출수록 연산량은 줄지만 whisper가 보는
  문맥이 짧아져 CER이 나빠질 수 있다. 헌장의 CER ±0.5%p 게이트로 확인해야 한다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

from nobody_stream.asr.compute_stats import ASRComputeStats

BYTES_PER_SAMPLE = 2  # s16le mono


class TimedWord(NamedTuple):
    """단어 하나와 그 구간. start/end 단위는 초."""

    start: float
    end: float
    text: str


@dataclass
class Hypothesis:
    """전사 1회의 결과.

    `segment_ends`는 버퍼를 어디서 자를지 고르는 데만 쓴다. 확정된 마지막 단어
    바로 뒤가 아니라 whisper가 스스로 끊은 세그먼트 경계에서 잘라야, 단어 중간을
    베어내 다음 전사의 문맥을 망치는 일이 없다.
    """

    words: list[TimedWord] = field(default_factory=list)
    segment_ends: list[float] = field(default_factory=list)


# (pcm, init_prompt) -> Hypothesis. 동기 함수이며 호출자가 스레드로 뺀다.
TranscribeFn = Callable[[bytes, str], Hypothesis]


class HypothesisBuffer:
    """두 번 연속 같은 접두사가 나온 부분만 확정하는 LocalAgreement-2 버퍼.

    `buffer`는 직전 가설 중 아직 확정되지 않은 꼬리, `new`는 방금 들어온 가설이다.
    """

    def __init__(self, sep: str = "") -> None:
        # faster-whisper의 word는 선행 공백을 포함해 나오므로 기본 sep은 빈 문자열이다.
        self.sep = sep
        self.committed_in_buffer: list[TimedWord] = []
        self.buffer: list[TimedWord] = []
        self.new: list[TimedWord] = []
        self.last_committed_time = 0.0
        self.last_committed_word: str | None = None

    def insert(self, words: list[TimedWord], offset: float) -> None:
        """새 가설을 절대 시간으로 옮겨 담는다.

        이미 확정된 시점보다 앞선 단어는 버린다(-0.1s는 타임스탬프 흔들림 여유).
        추가로, whisper가 확정 구간을 한 번 더 뱉는 경우를 대비해 확정된 꼬리와
        새 가설의 머리가 1~5단어 겹치면 그만큼 잘라낸다. 이게 없으면
        "네 네 네"처럼 같은 말이 반복되는 발화에서 중복 확정이 난다.
        """
        shifted = [TimedWord(w.start + offset, w.end + offset, w.text) for w in words]
        self.new = [w for w in shifted if w.start > self.last_committed_time - 0.1]
        if not self.new or not self.committed_in_buffer:
            return
        # 확정 지점과 새 가설의 시작이 1초 이상 떨어져 있으면 겹칠 일이 없다.
        if abs(self.new[0].start - self.last_committed_time) >= 1:
            return

        max_n = min(len(self.committed_in_buffer), len(self.new), 5)
        for n in range(1, max_n + 1):
            tail = self.sep.join(w.text for w in self.committed_in_buffer[-n:])
            head = self.sep.join(w.text for w in self.new[:n])
            if tail == head:
                del self.new[:n]
                break

    def flush(self) -> list[TimedWord]:
        """직전 가설과 새 가설의 최장 공통 접두사를 확정하고 돌려준다."""
        committed: list[TimedWord] = []
        while self.new and self.buffer:
            if self.new[0].text != self.buffer[0].text:
                break
            word = self.new.pop(0)
            self.buffer.pop(0)
            committed.append(word)
            self.last_committed_word = word.text
            self.last_committed_time = word.end
        # 확정되지 않은 나머지가 다음 라운드의 비교 대상이 된다.
        self.buffer = self.new
        self.new = []
        self.committed_in_buffer.extend(committed)
        return committed

    def pop_committed(self, time: float) -> None:
        """`time` 이전에 끝난 확정 단어는 겹침 검사 대상에서 뺀다 (버퍼 절단과 짝)."""
        while self.committed_in_buffer and self.committed_in_buffer[0].end <= time:
            self.committed_in_buffer.pop(0)

    def complete(self) -> list[TimedWord]:
        """아직 확정되지 않은 꼬리."""
        return list(self.buffer)

    def drain(self) -> list[TimedWord]:
        """꼬리를 확정 없이 꺼내 비운다. 스트림 종료 시 final을 만들 때만 쓴다."""
        tail, self.buffer = self.buffer, []
        return tail


class LocalAgreementStream:
    """오디오 버퍼와 가설 버퍼를 함께 굴리는 온라인 처리기.

    전사 함수를 주입받으므로 모델 없이 단위 테스트할 수 있다.
    """

    def __init__(
        self,
        transcribe: TranscribeFn,
        *,
        sample_rate: int = 16_000,
        sep: str = "",
        buffer_trimming_s: float = 15.0,
        prompt_chars: int = 200,
    ) -> None:
        self.transcribe = transcribe
        self.sample_rate = sample_rate
        self.sep = sep
        self.buffer_trimming_s = buffer_trimming_s
        self.prompt_chars = prompt_chars

        self.audio_buffer = bytearray()
        self.buffer_time_offset = 0.0  # audio_buffer[0]이 발화 시작에서 몇 초 지점인가
        self.committed: list[TimedWord] = []
        self.hypothesis = HypothesisBuffer(sep=sep)
        self.stats = ASRComputeStats()
        self._unprocessed_bytes = 0

    @property
    def _bytes_per_second(self) -> int:
        return self.sample_rate * BYTES_PER_SAMPLE

    def buffered_seconds(self) -> float:
        return len(self.audio_buffer) / self._bytes_per_second

    def insert_audio(self, pcm: bytes) -> None:
        self.audio_buffer.extend(pcm)
        self._unprocessed_bytes += len(pcm)
        self.stats.record_input(len(pcm) / self._bytes_per_second)

    def process(self) -> list[TimedWord]:
        """버퍼를 한 번 전사해 확정 가능한 단어를 확정하고, 필요하면 버퍼를 자른다."""
        if not self.audio_buffer:
            return []
        hypothesis = self._transcribe_buffer()
        self.hypothesis.insert(hypothesis.words, self.buffer_time_offset)
        committed = self.hypothesis.flush()
        self.committed.extend(committed)
        if committed and self.buffered_seconds() > self.buffer_trimming_s:
            self._trim_at_segment(hypothesis.segment_ends)
        return committed

    def finish(self) -> str:
        """스트림 종료: 남은 오디오를 반영하고 미확정 꼬리까지 합쳐 final 텍스트를 만든다.

        마지막 process() 이후 들어온 오디오가 있을 때만 한 번 더 전사한다.
        greedy가 항상 발화 전체를 한 번 더 도는 것과 달리, 여기서 도는 것은
        절단하고 남은 꼬리뿐이다 — 연산량 감소의 큰 축이다.
        """
        if self._unprocessed_bytes:
            self.process()
        self.committed.extend(self.hypothesis.drain())
        return self.text()

    def text(self) -> str:
        """지금까지 확정된 텍스트. partial로 내보내는 값이라 뒤집히지 않는다."""
        return self.sep.join(w.text for w in self.committed).strip()

    def _transcribe_buffer(self) -> Hypothesis:
        pcm = bytes(self.audio_buffer)
        self._unprocessed_bytes = 0
        self.stats.record_transcribe(len(pcm) / self._bytes_per_second)
        return self.transcribe(pcm, self._init_prompt())

    def _init_prompt(self) -> str:
        """버퍼 밖으로 잘려나간 확정 텍스트의 뒷부분 (whisper의 initial_prompt).

        절단으로 사라진 문맥을 텍스트로 돌려주지 않으면, 잘라낸 직후의 전사가
        문장 중간부터 시작하는 것처럼 보여 품질이 떨어진다.
        """
        outside = [w.text for w in self.committed if w.end <= self.buffer_time_offset]
        prompt: list[str] = []
        length = 0
        while outside and length < self.prompt_chars:
            word = outside.pop()
            length += len(word) + 1
            prompt.append(word)
        return self.sep.join(reversed(prompt)).strip()

    def _trim_at_segment(self, segment_ends: list[float]) -> None:
        """확정된 마지막 단어보다 앞에 있는 세그먼트 경계 중 가장 늦은 곳에서 자른다.

        마지막 세그먼트는 아직 말하는 중일 수 있어 후보에서 뺀다.
        """
        if not self.committed:
            return
        last_committed_end = self.committed[-1].end
        candidates = [
            end + self.buffer_time_offset
            for end in segment_ends[:-1]
            if end + self.buffer_time_offset <= last_committed_end
        ]
        if candidates:
            self._chunk_at(max(candidates))

    def _chunk_at(self, time: float) -> None:
        """`time`까지의 오디오를 버리고 시간 원점을 그만큼 옮긴다."""
        cut_frames = int((time - self.buffer_time_offset) * self.sample_rate)
        cut_bytes = min(max(cut_frames, 0) * BYTES_PER_SAMPLE, len(self.audio_buffer))
        if cut_bytes <= 0:
            return
        del self.audio_buffer[:cut_bytes]
        # 샘플 경계로 내림한 실제 절단량만큼만 옮겨야 오디오와 시간축이 어긋나지 않는다.
        self.buffer_time_offset += cut_bytes / self._bytes_per_second
        self.hypothesis.pop_committed(self.buffer_time_offset)
