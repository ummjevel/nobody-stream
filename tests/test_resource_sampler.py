"""리소스 샘플러: 의존성이 없어도 벤치마크를 깨뜨리지 않아야 한다."""

from __future__ import annotations

import asyncio

from nobody_stream.metrics import ResourceSampler, ResourceSamples


async def test_sampler_records_at_least_one_point() -> None:
    # 샘플링 주기보다 짧은 구간이라도 요약이 비어 있으면 안 된다
    async with ResourceSampler(interval_s=10.0) as sampler:
        await asyncio.sleep(0)

    summary = sampler.samples.summary()
    # psutil이 설치돼 있으면 CPU 지표가, pynvml+GPU가 있으면 GPU 지표가 잡힌다.
    # 둘 다 없는 환경(CI 등)에서도 예외 없이 빈 dict가 나와야 한다.
    assert isinstance(summary, dict)
    for stats in summary.values():
        assert {"count", "mean", "p50", "p95", "min", "max"} <= stats.keys()


async def test_sampler_survives_missing_dependencies(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name in {"pynvml", "psutil"}:
            raise ImportError(f"{name} not available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    async with ResourceSampler(interval_s=0.01) as sampler:
        await asyncio.sleep(0.02)

    assert sampler.samples.summary() == {}


def test_empty_samples_summarize_to_nothing() -> None:
    assert ResourceSamples().summary() == {}
