"""문장 경계 분리(split_sentences) 검증 — TTS 스트리밍 배선의 핵심 로직."""

from __future__ import annotations

from nobody_stream.tts.text_chunker import split_sentences


def test_complete_sentences_are_flushed() -> None:
    sentences, rest = split_sentences("안녕하세요. 반갑습니다! 오늘은")
    assert sentences == ["안녕하세요.", "반갑습니다!"]
    assert rest == " 오늘은"


def test_incomplete_text_stays_in_buffer() -> None:
    sentences, rest = split_sentences("아직 문장이 끝나지 않았")
    assert sentences == []
    assert rest == "아직 문장이 끝나지 않았"


def test_short_fragment_merges_into_next_sentence() -> None:
    sentences, rest = split_sentences("네. 알겠습니다, 바로 할게요.")
    assert sentences == ["네. 알겠습니다, 바로 할게요."]
    assert rest == ""


def test_newline_is_a_boundary() -> None:
    sentences, rest = split_sentences("첫 번째 줄입니다\n두 번째")
    assert sentences == ["첫 번째 줄입니다"]
    assert rest == "두 번째"


def test_trailing_quote_stays_with_sentence() -> None:
    sentences, _ = split_sentences('그는 "좋아요!" 라고 말했다. 그리고')
    assert sentences[0].startswith("그는")


def test_incremental_deltas_accumulate() -> None:
    buffer = ""
    flushed: list[str] = []
    for delta in ["안녕", "하세요", ". ", "반갑", "습니다."]:
        buffer += delta
        sentences, buffer = split_sentences(buffer)
        flushed.extend(sentences)
    if buffer.strip():
        flushed.append(buffer.strip())
    assert flushed == ["안녕하세요.", "반갑습니다."]
