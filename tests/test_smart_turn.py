"""SmartTurnDetector의 전처리/후처리 검증 (onnxruntime 세션은 mock).

실제 ONNX 가중치는 CI에 없다. 여기서 지키려는 건 upstream 규약이다:
16kHz 마지막 8초, 앞쪽 0 패딩, `input_features` (1, 80, 800) float32,
출력은 확률 그대로.
"""

from __future__ import annotations

import numpy as np
import pytest

from nobody_stream.turn.smart_turn import (
    SAMPLE_RATE,
    SmartTurnDetector,
    fit_window,
    log_mel_features,
    mel_filter_bank,
    pcm16_to_float32,
)


class FakeSession:
    """onnxruntime.InferenceSession 대역. 넘어온 텐서를 그대로 붙잡아 둔다."""

    def __init__(self, output: float) -> None:
        self.output = output
        self.fed: dict[str, np.ndarray] = {}

    def get_inputs(self) -> list[object]:
        return [type("I", (), {"name": "input_features"})()]

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.fed = feed
        return [np.array([[self.output]], dtype=np.float32)]


def detector(output: float, threshold: float = 0.5) -> SmartTurnDetector:
    obj = SmartTurnDetector.__new__(SmartTurnDetector)  # __init__은 실제 모델을 연다
    obj.session = FakeSession(output)
    obj.threshold = threshold
    obj.window_s = 8.0
    obj.model_path = "<fake>"
    return obj


def silence_pcm(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * SAMPLE_RATE)


def test_fit_window_pads_at_the_front() -> None:
    """짧은 오디오는 앞을 채운다. 뒤를 채우면 발화가 한참 전에 끝난 것처럼 보인다."""
    samples = np.ones(2 * SAMPLE_RATE, dtype=np.float32)
    fitted = fit_window(samples)

    assert len(fitted) == 8 * SAMPLE_RATE
    assert fitted[: 6 * SAMPLE_RATE].max() == 0.0
    assert fitted[-1] == 1.0


def test_fit_window_keeps_the_tail_of_long_audio() -> None:
    samples = np.arange(20 * SAMPLE_RATE, dtype=np.float32)
    fitted = fit_window(samples)

    assert len(fitted) == 8 * SAMPLE_RATE
    assert fitted[-1] == samples[-1]


def test_mel_filter_bank_shape_and_normalization() -> None:
    filters = mel_filter_bank()

    assert filters.shape == (201, 80)
    assert (filters >= 0).all()
    # slaney 정규화 후에도 모든 필터가 살아 있어야 한다 (빈 필터 = 대역 누락)
    assert (filters.sum(axis=0) > 0).all()


def test_log_mel_features_shape_and_range() -> None:
    rng = np.random.default_rng(0)
    features = log_mel_features(fit_window(rng.standard_normal(3 * SAMPLE_RATE).astype("f4")))

    assert features.shape == (80, 800)
    assert features.dtype == np.float32
    # whisper 정규화: log10 후 max-8 클램프 → (x+4)/4 이므로 폭이 정확히 2.0
    assert features.max() - features.min() == pytest.approx(2.0, abs=1e-5)


def test_predict_feeds_the_expected_tensor() -> None:
    det = detector(0.8)
    decision = det.predict(silence_pcm(1.0))

    features = det.session.fed["input_features"]
    assert features.shape == (1, 80, 800)
    assert features.dtype == np.float32
    assert decision.complete is True
    assert decision.probability == pytest.approx(0.8)
    assert decision.audio_duration == pytest.approx(1.0)


def test_threshold_is_configurable() -> None:
    assert detector(0.8, threshold=0.9).predict(silence_pcm(1.0)).complete is False
    assert detector(0.8, threshold=0.5).predict(silence_pcm(1.0)).complete is True


def test_out_of_range_output_is_passed_through_sigmoid() -> None:
    """출력 텐서 이름이 logits다. 재양자화/버전 교체로 sigmoid가 빠져도 조용히 틀리면 안 된다."""
    decision = detector(2.0).predict(silence_pcm(1.0))

    assert decision.probability == pytest.approx(1 / (1 + np.exp(-2.0)))
    assert 0.0 <= decision.probability <= 1.0


def test_non_16k_audio_is_rejected() -> None:
    with pytest.raises(ValueError, match="16kHz"):
        detector(0.8).predict(silence_pcm(1.0), sample_rate=8_000)


def test_pcm16_round_trip() -> None:
    samples = pcm16_to_float32(np.array([0, 16384, -32768], dtype=np.int16).tobytes())

    assert samples == pytest.approx([0.0, 0.5, -1.0])
