"""GPU/CPU 사용률 백그라운드 샘플링 (Phase 3).

동시 세션 수를 올릴 때 "latency가 나빠진 이유가 GPU 포화인가 CPU 병목인가"를
가르려면 벤치마크와 같은 구간의 리소스 곡선이 필요하다.

pynvml/psutil은 optional(`pip install -e ".[bench]"`)이고, 없으면 조용히
해당 지표만 비운다 — 리소스 계측 때문에 벤치마크 자체가 실패하면 안 된다.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import Any

from nobody_stream.metrics.aggregate import describe


@dataclass
class ResourceSamples:
    gpu_util_pct: list[float] = field(default_factory=list)
    gpu_mem_used_gb: list[float] = field(default_factory=list)
    cpu_pct: list[float] = field(default_factory=list)
    rss_gb: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, values in {
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_mem_used_gb": self.gpu_mem_used_gb,
            "cpu_pct": self.cpu_pct,
            "rss_gb": self.rss_gb,
        }.items():
            if values:
                out[name] = describe(values).as_dict(digits=2)
        return out


class ResourceSampler:
    """`async with`로 감싼 구간 동안 주기적으로 리소스를 기록한다.

        async with ResourceSampler() as sampler:
            ...벤치마크...
        print(sampler.samples.summary())
    """

    def __init__(self, interval_s: float = 1.0, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.samples = ResourceSamples()
        self._task: asyncio.Task[None] | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._process: Any = None

    def _setup(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:  # noqa: BLE001 - GPU 없거나 드라이버 미설치면 그냥 건너뛴다
            self._nvml = None
        try:
            import psutil

            self._process = psutil.Process()
            self._process.cpu_percent()  # 첫 호출은 0.0을 반환하므로 버린다
        except Exception:  # noqa: BLE001
            self._process = None

    def sample_once(self) -> None:
        if self._nvml is not None and self._handle is not None:
            with contextlib.suppress(Exception):
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                self.samples.gpu_util_pct.append(float(util.gpu))
                self.samples.gpu_mem_used_gb.append(mem.used / 1024**3)
        if self._process is not None:
            with contextlib.suppress(Exception):
                self.samples.cpu_pct.append(self._process.cpu_percent())
                self.samples.rss_gb.append(self._process.memory_info().rss / 1024**3)

    async def _loop(self) -> None:
        while True:
            self.sample_once()
            await asyncio.sleep(self.interval_s)

    async def __aenter__(self) -> ResourceSampler:
        self._setup()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        # 구간이 샘플링 주기보다 짧아도 최소 한 점은 남긴다
        if not self.samples.cpu_pct and not self.samples.gpu_util_pct:
            self.sample_once()
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
