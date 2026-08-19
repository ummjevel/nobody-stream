"""LLM token 스트림을 문장 단위로 모으는 헬퍼.

TTS는 문장 경계에서 합성해야 prosody가 자연스럽고, 첫 문장이 완성되는
즉시 합성을 시작해야 TTFA가 낮아진다 (docs/research 결론 #2).
"""

from __future__ import annotations

import re

# 한국어/영어 문장 종결 + 개행. 종결 부호 뒤 따옴표/괄호까지 문장에 포함한다.
_SENTENCE_END = re.compile(r"([.!?。！？…]+[\"')\]]?|\n+)")


def split_sentences(buffer: str, min_chars: int = 4) -> tuple[list[str], str]:
    """완성된 문장 리스트와 아직 미완성인 나머지를 반환한다.

    min_chars보다 짧은 조각("네." 등)은 다음 조각과 합쳐 어색한
    초단문 합성을 피한다.
    """
    parts = _SENTENCE_END.split(buffer)
    sentences: list[str] = []
    current = ""
    # parts는 [본문, 구분자, 본문, 구분자, ..., 나머지] 형태
    for i in range(0, len(parts) - 1, 2):
        current += parts[i] + parts[i + 1]
        if len(current.strip()) >= min_chars:
            sentences.append(current.strip())
            current = ""
    remainder = current + parts[-1]
    return sentences, remainder
