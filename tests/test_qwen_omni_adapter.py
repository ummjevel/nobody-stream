"""Qwen3-Omni 어댑터의 서버 없이 검증 가능한 부분: WAV 인코딩과 델타 파싱."""

from __future__ import annotations

import base64
import io
import wave
from types import SimpleNamespace

from nobody_stream.s2s import extract_audio_b64, pcm_to_wav_base64


def test_pcm_is_wrapped_in_valid_wav_container() -> None:
    pcm = b"\x01\x02" * 1600  # 100ms @ 16kHz s16le

    encoded = pcm_to_wav_base64(pcm, sample_rate=16_000, channels=1, sample_width=2)

    with wave.open(io.BytesIO(base64.b64decode(encoded)), "rb") as wav:
        assert wav.getframerate() == 16_000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == pcm


def test_extract_audio_from_typed_delta() -> None:
    delta = SimpleNamespace(audio=SimpleNamespace(data="QUJD"), model_extra=None)
    assert extract_audio_b64(delta) == "QUJD"


def test_extract_audio_from_model_extra() -> None:
    # 스키마가 모델에 정의되지 않은 버전에서는 model_extra로 넘어온다
    delta = SimpleNamespace(audio=None, model_extra={"audio": {"data": "QUJD"}})
    assert extract_audio_b64(delta) == "QUJD"


def test_extract_audio_returns_none_for_text_only_delta() -> None:
    delta = SimpleNamespace(audio=None, model_extra={}, content="안녕하세요")
    assert extract_audio_b64(delta) is None
