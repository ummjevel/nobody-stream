"""동시 세션 부하 테스트 (Phase 3).

    # 서버를 먼저 띄운 뒤
    python benchmarks/run_concurrency_bench.py --sessions 1 10 50 \
        --input fixtures/hello_ko.wav --url ws://localhost:8080/ws

세션 수를 늘려가며 같은 fixture를 동시에 흘려보내고, 세션 수별로
latency 분포(p50/p95)와 GPU/CPU 사용률을 함께 기록한다. "세션이 늘 때
무엇이 먼저 무너지는가"를 보는 것이 목적이라 두 축을 같은 구간에서 잰다.

주의: 리소스 샘플링은 이 클라이언트 프로세스 기준이다. GPU 지표는 장치 전체라
서버와 같은 머신에서 돌릴 때만 의미가 있다 (CPU/RSS는 클라이언트 값).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from ws_client import SessionResult, run_session

from nobody_stream.metrics import ResourceSampler, aggregate


async def run_wave(url: str, wav_path: str, sessions: int, realtime: bool) -> dict:
    """세션 N개를 동시에 시작해 전부 끝날 때까지 기다린다."""
    async with ResourceSampler(interval_s=1.0) as sampler:
        started = asyncio.get_running_loop().time()
        results: list[SessionResult] = await asyncio.gather(
            *(run_session(url, wav_path, realtime=realtime) for _ in range(sessions))
        )
        wall = asyncio.get_running_loop().time() - started

    failed = [r for r in results if r.error]
    summaries = [s for r in results for s in r.turn_summaries]

    report: dict = {
        "sessions": sessions,
        "wall_time_s": round(wall, 2),
        "ok": len(results) - len(failed),
        "failed": len(failed),
        "turns": len(summaries),
        "latency_s": aggregate(summaries) if summaries else {},
        "resources": sampler.samples.summary(),
    }
    if failed:
        # 전부 같은 이유로 실패하는 경우가 대부분이라 앞의 몇 개만 남긴다
        report["errors"] = sorted({r.error for r in failed if r.error})[:3]
    if summaries:
        # 성공한 세션으로만 평균낸다. 전체로 나누면 실패한 세션의 0이 섞여
        # 값이 끌려 내려간다 - 24세션 측정에서 14개가 연결 실패하자 14.0s여야 할
        # 오디오 길이가 6.16s로 나왔고, RTF는 분모가 이 값이라 함께 왜곡됐다.
        ok_results = [r for r in results if not r.error]
        if ok_results:
            report["audio_duration_s"] = round(
                sum(r.audio_duration_s for r in ok_results) / len(ok_results), 2
            )
        # 실패가 있으면 지표를 그대로 믿으면 안 된다는 신호를 결과에 남긴다
        if failed:
            report["survivorship_warning"] = (
                f"{len(failed)}/{sessions} 세션 실패 - latency 지표는 성공한 "
                f"{len(ok_results)}개만 반영하므로 판정에 쓰지 말 것"
            )
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://localhost:8080/ws")
    parser.add_argument("--input", default="fixtures/hello_ko.wav")
    parser.add_argument(
        "--sessions", type=int, nargs="+", default=[1, 10, 50], help="측정할 동시 세션 수들"
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="오디오를 실시간 속도가 아니라 최대 속도로 밀어넣는다 (처리량 측정)",
    )
    parser.add_argument("--output", default="results/concurrency.json")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="측정 전에 버리는 세션 수. 0이면 콜드 스타트가 첫 측정에 섞인다.",
    )
    args = parser.parse_args()

    for i in range(args.warmup):
        print(f"== warmup {i + 1}/{args.warmup} (버려짐)...", file=sys.stderr, flush=True)
        warm = await run_wave(args.url, args.input, 1, realtime=not args.no_realtime)
        if warm["failed"]:
            print(f"   warmup 실패: {warm.get('errors')}", file=sys.stderr, flush=True)

    reports = []
    for count in args.sessions:
        print(f"== {count} concurrent session(s)...", file=sys.stderr, flush=True)
        report = await run_wave(args.url, args.input, count, realtime=not args.no_realtime)
        reports.append(report)
        e2e = report["latency_s"].get("e2e_response", {})
        print(
            f"   ok={report['ok']}/{count} turns={report['turns']} "
            f"e2e p50={e2e.get('p50', '-')}s p95={e2e.get('p95', '-')}s "
            f"wall={report['wall_time_s']}s",
            file=sys.stderr,
            flush=True,
        )
        if report["failed"]:
            print(f"   errors: {report.get('errors')}", file=sys.stderr, flush=True)

    out_path = Path(args.output)
    await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        out_path.write_text, json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    print(f"saved: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
