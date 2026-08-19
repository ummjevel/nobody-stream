"""여러 턴/세션의 latency를 모아 분포로 요약한다 (Phase 3).

TurnMetrics는 턴 하나짜리라, "세션 20개를 동시에 돌렸을 때 p95가 얼마나 나빠지는가"
같은 질문에는 답하지 못한다. 이 모듈이 그 위층이다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def percentile(values: Sequence[float], p: float) -> float:
    """선형 보간 백분위수 (numpy.percentile 기본값과 동일한 정의).

    표본이 적을 때 nearest-rank는 p95가 곧 최댓값이 되어버려 분포를 못 본다.
    """
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 <= p <= 100:
        raise ValueError(f"percentile out of range: {p}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


@dataclass(frozen=True)
class Distribution:
    count: int
    mean: float
    p50: float
    p95: float
    min: float
    max: float

    def as_dict(self, digits: int = 3) -> dict[str, float]:
        return {
            "count": self.count,
            "mean": round(self.mean, digits),
            "p50": round(self.p50, digits),
            "p95": round(self.p95, digits),
            "min": round(self.min, digits),
            "max": round(self.max, digits),
        }


def describe(values: Sequence[float]) -> Distribution:
    return Distribution(
        count=len(values),
        mean=sum(values) / len(values),
        p50=percentile(values, 50),
        p95=percentile(values, 95),
        min=min(values),
        max=max(values),
    )


def aggregate(summaries: Iterable[dict[str, float]]) -> dict[str, dict[str, float]]:
    """`TurnMetrics.summary()` 여러 개를 지표별 분포로 접는다.

    턴마다 존재하는 키가 다를 수 있으므로(예: VAD 없는 벤치에는
    vad_to_asr_partial이 없다) 있는 값만 모은다.
    """
    collected: dict[str, list[float]] = {}
    for summary in summaries:
        for key, value in summary.items():
            collected.setdefault(key, []).append(value)
    return {key: describe(values).as_dict() for key, values in sorted(collected.items())}
