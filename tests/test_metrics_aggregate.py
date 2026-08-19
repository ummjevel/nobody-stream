"""지표 집계: 백분위수 정의와 턴별 키가 다른 경우의 처리."""

from __future__ import annotations

import pytest

from nobody_stream.metrics.aggregate import aggregate, describe, percentile


def test_percentile_matches_linear_interpolation() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 2.5
    assert percentile(values, 100) == 4.0


def test_percentile_interpolates_between_samples() -> None:
    # 위치 = (5-1) * 0.95 = 3.8 → 40과 50 사이 80% 지점 = 48
    assert percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)


def test_percentile_handles_single_sample() -> None:
    assert percentile([7.5], 95) == 7.5


def test_percentile_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50)


def test_describe_reports_full_shape() -> None:
    dist = describe([1.0, 2.0, 3.0]).as_dict()
    assert dist == {"count": 3, "mean": 2.0, "p50": 2.0, "p95": 2.9, "min": 1.0, "max": 3.0}


def test_aggregate_folds_summaries_per_key() -> None:
    result = aggregate(
        [
            {"llm_ttft": 0.5, "e2e_response": 1.0},
            {"llm_ttft": 0.7, "e2e_response": 1.4},
        ]
    )
    assert result["llm_ttft"]["p50"] == pytest.approx(0.6)
    assert result["e2e_response"]["count"] == 2


def test_aggregate_tolerates_missing_keys() -> None:
    # VAD 없는 벤치에는 vad_to_asr_partial이 없다
    result = aggregate([{"llm_ttft": 0.5, "vad_to_asr_partial": 0.2}, {"llm_ttft": 0.9}])

    assert result["llm_ttft"]["count"] == 2
    assert result["vad_to_asr_partial"]["count"] == 1
