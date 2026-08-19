"""LocalAgreement-2 확정/절단 로직 (모델 없이 순수 로직만).

전사 함수를 주입할 수 있게 만들어 둔 덕분에, 여기서는 "타임라인을 정확히 아는
이상적인 ASR"을 가짜로 세워 놓고 offset/트리밍 계산만 따로 검증한다.
실제 whisper가 끼면 확정 로직 버그와 인식 오류를 구분할 수 없다.
"""

from __future__ import annotations

from nobody_stream.asr.local_agreement import (
    BYTES_PER_SAMPLE,
    Hypothesis,
    HypothesisBuffer,
    LocalAgreementStream,
    TimedWord,
)

SAMPLE_RATE = 16_000


def w(start: float, end: float, text: str) -> TimedWord:
    return TimedWord(start, end, text)


def texts(words: list[TimedWord]) -> list[str]:
    return [word.text for word in words]


# --- HypothesisBuffer: 확정 규칙 -------------------------------------------------


def test_first_hypothesis_commits_nothing() -> None:
    """가설이 하나뿐이면 '두 번 연속 일치'가 성립할 수 없다."""
    buffer = HypothesisBuffer()
    buffer.insert([w(0.0, 0.5, "안녕"), w(0.5, 1.0, "하세요")], offset=0.0)

    assert buffer.flush() == []
    assert texts(buffer.complete()) == ["안녕", "하세요"]


def test_longest_common_prefix_is_committed() -> None:
    buffer = HypothesisBuffer()
    buffer.insert([w(0.0, 0.5, "오늘"), w(0.5, 1.0, "날씨"), w(1.0, 1.4, "어")], offset=0.0)
    buffer.flush()

    buffer.insert([w(0.0, 0.5, "오늘"), w(0.5, 1.0, "날씨"), w(1.0, 1.6, "어때요")], offset=0.0)
    committed = buffer.flush()

    # 접두사 두 단어만 확정되고, 갈린 지점부터는 다음 라운드로 미룬다.
    assert texts(committed) == ["오늘", "날씨"]
    assert texts(buffer.complete()) == ["어때요"]
    assert buffer.last_committed_time == 1.0


def test_shrinking_hypothesis_commits_only_the_overlap() -> None:
    """새 가설이 직전보다 짧아지는 경우 (뒷부분을 whisper가 스스로 철회한다).

    철회된 꼬리는 확정된 적이 없으므로 그냥 사라져야 하고, 확정된 접두사는
    그대로 남아야 한다.
    """
    buffer = HypothesisBuffer()
    buffer.insert([w(0.0, 0.5, "오늘"), w(0.5, 1.0, "날씨"), w(1.0, 1.5, "어때")], offset=0.0)
    buffer.flush()

    buffer.insert([w(0.0, 0.5, "오늘"), w(0.5, 1.0, "날씨")], offset=0.0)
    committed = buffer.flush()

    assert texts(committed) == ["오늘", "날씨"]
    assert buffer.complete() == []  # "어때"는 확정 전에 철회됐다


def test_words_before_the_commit_point_are_dropped() -> None:
    buffer = HypothesisBuffer()
    buffer.insert([w(0.0, 0.5, "감사"), w(0.5, 1.0, "합니다")], offset=0.0)
    buffer.flush()
    buffer.insert([w(0.0, 0.5, "감사"), w(0.5, 1.0, "합니다")], offset=0.0)
    buffer.flush()

    # 이미 1.0s까지 확정됐으므로 그 앞 단어를 다시 받아도 무시한다.
    buffer.insert([w(0.0, 0.5, "감사")], offset=0.0)
    assert buffer.new == []


def test_repeated_ngram_at_the_seam_is_removed() -> None:
    """확정 구간을 whisper가 통째로 다시 뱉는 경우 (반복 발화에서 흔하다).

    시간 필터만으로는 못 거른다 — 타임스탬프가 확정 지점 이후로 밀려 나오기
    때문이다. 확정된 꼬리와 새 가설 머리의 n-gram 일치로 잘라내야 "감사합니다"가
    두 번 확정되지 않는다.

    대가: 화자가 실제로 같은 말을 연달아 두 번 하면 한 번으로 줄어들 수 있다.
    ufal/whisper_streaming의 원 구현이 감수하는 트레이드오프를 그대로 따른다.
    """
    buffer = HypothesisBuffer()
    for _ in range(2):
        buffer.insert([w(0.0, 0.5, "감사"), w(0.5, 1.0, "합니다")], offset=0.0)
        buffer.flush()
    assert buffer.last_committed_time == 1.0

    buffer.insert(
        [w(0.95, 1.45, "감사"), w(1.45, 1.95, "합니다"), w(1.95, 2.4, "정말")],
        offset=0.0,
    )

    assert texts(buffer.new) == ["정말"]


def test_pop_committed_forgets_words_behind_the_cut() -> None:
    buffer = HypothesisBuffer()
    buffer.committed_in_buffer = [w(0.0, 0.5, "가"), w(0.5, 1.0, "나"), w(1.0, 1.5, "다")]

    buffer.pop_committed(1.0)

    assert texts(buffer.committed_in_buffer) == ["다"]


# --- LocalAgreementStream: 오디오 버퍼 절단과 시간축 ------------------------------


class OracleTranscriber:
    """타임라인을 정확히 아는 이상적인 ASR.

    주어진 오디오 창(= 아직 안 잘린 버퍼)에 완전히 들어가는 단어만, **창 시작
    기준 상대 시간**으로 돌려준다. whisper가 매번 상대 시간을 뱉는 것과 같은
    조건이라, offset 계산이 틀리면 바로 단어가 새거나 겹친다.
    """

    def __init__(
        self,
        words: list[TimedWord],
        sample_rate: int = SAMPLE_RATE,
        words_per_segment: int = 2,
    ) -> None:
        self.words = words
        self.sample_rate = sample_rate
        self.words_per_segment = words_per_segment
        self.fed_s = 0.0  # 지금까지 스트림에 넣은 오디오 총 길이
        self.windows: list[tuple[float, float]] = []  # (창 시작, 창 길이)
        self.prompts: list[str] = []

    def __call__(self, pcm: bytes, init_prompt: str) -> Hypothesis:
        window_s = len(pcm) / (self.sample_rate * BYTES_PER_SAMPLE)
        start = self.fed_s - window_s
        self.windows.append((round(start, 4), round(window_s, 4)))
        self.prompts.append(init_prompt)

        inside = [
            TimedWord(word.start - start, word.end - start, word.text)
            for word in self.words
            if word.start >= start - 1e-6 and word.end <= self.fed_s + 1e-6
        ]
        # whisper처럼 몇 단어씩 묶어 세그먼트를 만든다. 절단 지점 후보가 된다.
        segment_ends = [
            group[-1].end
            for group in (
                inside[i : i + self.words_per_segment]
                for i in range(0, len(inside), self.words_per_segment)
            )
        ]
        return Hypothesis(words=inside, segment_ends=segment_ends)


def silence(seconds: float, sample_rate: int = SAMPLE_RATE) -> bytes:
    return b"\x00" * (int(seconds * sample_rate) * BYTES_PER_SAMPLE)


def timeline(word_texts: list[str], word_s: float = 0.5) -> list[TimedWord]:
    return [
        TimedWord(i * word_s, (i + 1) * word_s, text) for i, text in enumerate(word_texts)
    ]


WORDS = ["오늘", "날씨", "어떤지", "알려", "주시면", "정말", "감사", "하겠", "습니", "다"]


def run_stream(
    buffer_trimming_s: float, step_s: float = 0.5
) -> tuple[LocalAgreementStream, OracleTranscriber, list[str]]:
    """0.5초짜리 단어 10개(총 5초)를 step_s 간격으로 흘려보낸다."""
    oracle = OracleTranscriber(timeline(WORDS))
    stream = LocalAgreementStream(oracle, buffer_trimming_s=buffer_trimming_s)
    partials: list[str] = []
    for _ in range(int(5.0 / step_s)):
        stream.insert_audio(silence(step_s))
        oracle.fed_s += step_s
        if stream.process():
            partials.append(stream.text())
    return stream, oracle, partials


def test_final_text_is_complete_without_trimming() -> None:
    stream, _oracle, _partials = run_stream(buffer_trimming_s=99.0)

    assert stream.finish() == "".join(WORDS)
    assert stream.buffer_time_offset == 0.0  # 절단이 걸리지 않았다


def test_trimming_keeps_the_transcript_contiguous() -> None:
    """절단이 걸려도 단어가 새거나 중복되면 안 된다 — 청크 경계를 걸친 확정.

    확정 직후 버퍼를 자르면 다음 전사의 타임스탬프 원점이 바뀐다. offset을
    안 더하면 이미 확정된 시각보다 앞선 것으로 보여 단어가 통째로 버려지고,
    두 번 더하면 같은 단어가 다시 확정된다. 최종 텍스트 일치가 그 판정이다.
    """
    stream, oracle, _partials = run_stream(buffer_trimming_s=1.5)

    assert stream.buffer_time_offset > 0.0  # 실제로 잘렸다
    assert stream.finish() == "".join(WORDS)
    # 절단 이후에는 창이 발화 시작이 아닌 지점에서 열린다
    assert any(start > 0.0 for start, _length in oracle.windows)


def test_partials_only_grow() -> None:
    """확정된 접두사는 다시 바뀌지 않는다 — greedy 대비 이 정책의 존재 이유."""
    _stream, _oracle, partials = run_stream(buffer_trimming_s=1.5)

    assert len(partials) >= 2
    for earlier, later in zip(partials, partials[1:], strict=False):
        assert later.startswith(earlier)


def test_trimming_bounds_the_decoded_window() -> None:
    """절단이 걸리면 전사 창이 무한정 자라지 않는다 (O(n^2) 제거)."""
    stream, oracle, _partials = run_stream(buffer_trimming_s=1.5)
    stream.finish()

    longest_window = max(length for _start, length in oracle.windows)
    assert longest_window <= 2.5  # 임계값 + 다음 확정까지의 여유
    # greedy라면 0.5+1.0+...+5.0 = 27.5s에 final 5.0s가 더 붙는다.
    assert stream.stats.decoded_audio_s < 0.6 * 32.5
    assert stream.stats.utterance_audio_s == 5.0


def test_init_prompt_carries_the_trimmed_away_context() -> None:
    """잘라낸 앞부분은 텍스트 프롬프트로 되돌려줘야 문맥이 끊기지 않는다."""
    stream, oracle, _partials = run_stream(buffer_trimming_s=1.5)
    stream.finish()

    assert any(prompt for prompt in oracle.prompts)
    assert oracle.prompts[-1] in "".join(WORDS)


def test_finish_without_any_partial_still_transcribes_once() -> None:
    """partial_interval_s를 크게 잡아 process()를 한 번도 안 부른 경우.

    (configs/cascade.local.yaml의 partial_interval_s: 999 경로)
    """
    oracle = OracleTranscriber(timeline(WORDS))
    stream = LocalAgreementStream(oracle)
    stream.insert_audio(silence(5.0))
    oracle.fed_s = 5.0

    assert stream.finish() == "".join(WORDS)
    assert stream.stats.transcribe_calls == 1  # greedy와 동일 — 이 설정에선 이득이 없다


def test_empty_stream_is_a_no_op() -> None:
    oracle = OracleTranscriber([])
    stream = LocalAgreementStream(oracle)

    assert stream.finish() == ""
    assert stream.stats.transcribe_calls == 0
