"""턴 종료 정책 A/B: 현행 침묵 임계값 vs Smart Turn v3 (docs/experiments.md 후보 C).

    PYTHONPATH=src python benchmarks/run_turn_policy_eval.py \
        --fixtures fixtures/turn --model ~/models/smart-turn/smart-turn-v3.2-cpu.onnx

CPU만 쓴다 (Silero VAD + onnxruntime CPU). GPU는 건드리지 않는다.

## 무엇을 어떻게 재는가

fixture WAV를 **실시간 속도로** 100ms 청크씩 진짜 `VoiceSession`에 밀어 넣는다.
빨리 감으면 grace 타이머(벽시계 기준)의 의미가 사라져 정책 비교가 성립하지 않는다.
파이프라인은 아무 것도 하지 않는 null 구현이라 측정에 ASR/LLM/TTS가 섞이지 않는다.

세션이 내보내는 `turn_start` 시각을 오디오 타임라인 좌표(첫 청크 투입 = 0s)로
환산해 manifest의 ground truth와 비교한다.

- **false-interrupt rate**: 미완결 발화 10개 중, 사용자가 말을 잇기(`hold_until_s`)
  전에 턴을 커밋해버린 비율. 헌장의 "미완결인데 턴 종료로 판정"이 이것이다.
- **endpoint latency**: 마지막 커밋 시각 − `true_end_s`. 실제로 말이 끝난 뒤
  얼마나 지나 턴이 확정됐는가.
- **inference p95**: 세션이 실제로 돌린 smart-turn 추론 1회당 CPU 시간.
  침묵 정책은 모델이 없으므로 0이다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from nobody_stream.core.interfaces import VoicePipeline
from nobody_stream.core.types import AudioChunk, now

CHUNK_MS = 100


class NullPipeline(VoicePipeline):
    """오디오를 받고 아무 것도 내지 않는다. 턴 경계만 재고 싶을 때 쓴다."""

    async def run(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        async for _ in audio:
            pass
        return
        yield  # pragma: no cover - AsyncIterator로 만들기 위한 죽은 코드


def read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes()), wav.getframerate()


async def replay(item: dict[str, Any], root: Path, session: Any) -> list[dict[str, Any]]:
    """WAV 하나를 실시간으로 흘려보내고 (이벤트, 오디오 타임라인 시각)을 모은다."""
    pcm, rate = read_wav(root / item["wav"])
    frame_bytes = rate * CHUNK_MS // 1000 * 2
    chunks = [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes)]

    events: list[dict[str, Any]] = []
    started = 0.0

    def on_event(event: dict[str, Any]) -> None:
        events.append({**event, "at_s": round(now() - started, 3)})

    session.on_event = on_event

    async def source() -> AsyncIterator[AudioChunk]:
        nonlocal started
        started = now()
        for index, data in enumerate(chunks):
            # 벽시계 기준으로 스케줄한다. sleep(0.1)을 반복하면 드리프트가 쌓여
            # 후반부 이벤트 시각이 수백 ms 밀린다.
            if (delay := started + index * CHUNK_MS / 1000 - now()) > 0:
                await asyncio.sleep(delay)
            yield AudioChunk(data=data, sample_rate=rate)

    async for _ in session.run(source()):
        pass
    return events


def score(item: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    commits = [e for e in events if e["type"] == "turn_start"]
    inferences = [e["inference_ms"] for e in events if "inference_ms" in e]

    result: dict[str, Any] = {
        "id": item["id"],
        "label": item["label"],
        "mode": item.get("mode", "single"),
        "commits": len(commits),
        "commit_times_s": [e["at_s"] for e in commits],
        "holds": sum(1 for e in events if e["type"] == "turn_hold"),
        "inference_ms": inferences,
    }
    if commits:
        # 마지막 커밋이 "말이 다 끝난 뒤의 확정"이다. 그 앞 커밋은 잘라먹은 것.
        result["endpoint_latency_s"] = round(commits[-1]["at_s"] - item["true_end_s"], 3)
    if item["label"] == "incomplete":
        # 사용자가 말을 다시 잇기 전에 커밋했으면 잘라먹은 것이다
        result["false_interrupt"] = any(e["at_s"] < item["hold_until_s"] for e in commits)
        result["probabilities"] = [e["probability"] for e in events if "probability" in e]
    return result


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(policy: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    incomplete = [r for r in rows if r["label"] == "incomplete"]
    latencies = [r["endpoint_latency_s"] for r in rows if "endpoint_latency_s" in r]
    inferences = [ms for r in rows for ms in r["inference_ms"]]
    interrupts = sum(1 for r in incomplete if r.get("false_interrupt"))
    return {
        "policy": policy,
        "items": len(rows),
        "false_interrupt_rate": round(interrupts / len(incomplete), 3) if incomplete else 0.0,
        "false_interrupts": f"{interrupts}/{len(incomplete)}",
        "endpoint_latency_s": {
            "p50": round(statistics.median(latencies), 3) if latencies else None,
            "mean": round(statistics.fmean(latencies), 3) if latencies else None,
            "p95": round(percentile(latencies, 0.95), 3) if latencies else None,
        },
        "inference_ms": {
            "count": len(inferences),
            "p50": round(statistics.median(inferences), 2) if inferences else 0.0,
            "p95": round(percentile(inferences, 0.95), 2) if inferences else 0.0,
            "max": round(max(inferences), 2) if inferences else 0.0,
        },
        # 미완결 fixture는 만드는 방식이 두 가지고 결과가 크게 다르다.
        # 합쳐서만 보면 "모델이 못 잡은 것"과 "fixture가 그렇게 들리는 것"이 섞인다.
        "by_mode": {
            mode: "{}/{}".format(
                sum(1 for r in incomplete if r["mode"] == mode and r.get("false_interrupt")),
                sum(1 for r in incomplete if r["mode"] == mode),
            )
            for mode in sorted({r["mode"] for r in incomplete})
        },
        "missing_commit": [r["id"] for r in rows if not r["commits"]],
    }


def build_detector(args: argparse.Namespace) -> Any:
    """감지기 생성 + 워밍업. 이벤트 루프 밖에서 한 번만 한다."""
    from nobody_stream.turn import SmartTurnDetector

    detector = SmartTurnDetector(
        model_path=args.model,  # SmartTurnDetector가 ~ 를 펴준다
        threshold=args.threshold,
        num_threads=args.num_threads,
    )
    detector.predict(bytes(32000))  # 콜드 스타트 1회 제외 (헌장 공통 규약)
    return detector


async def run_policy(
    policy: str,
    manifest: dict[str, Any],
    root: Path,
    args: argparse.Namespace,
    detector: Any = None,
) -> list[dict[str, Any]]:
    from nobody_stream.serving import VoiceSession
    from nobody_stream.vad import SileroVAD

    vad = SileroVAD(threshold=args.vad_threshold, min_silence_duration_ms=args.min_silence_ms)

    rows = []
    for item in manifest["items"]:
        session = VoiceSession(
            pipeline=NullPipeline(),
            vad=vad,
            turn_detector=detector,
            turn_grace_ms=args.grace_ms,
        )
        events = await replay(item, root, session)
        row = score(item, events)
        rows.append(row)
        flag = "CUT" if row.get("false_interrupt") else "   "
        print(
            f"  {flag} {row['id']:<14} commits={row['commits']} holds={row['holds']} "
            f"latency={row.get('endpoint_latency_s')}s",
            flush=True,
        )
    return rows


async def run_all(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {"config": vars(args), "policies": {}}
    root = Path(args.fixtures)
    for policy in args.policies.split(","):
        print(f"== {policy}", flush=True)
        detector = build_detector(args) if policy == "smart-turn" else None
        rows = await run_policy(policy, manifest, root, args, detector)
        report["policies"][policy] = {"summary": summarize(policy, rows), "items": rows}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", default="fixtures/turn")
    parser.add_argument("--model", default="~/models/smart-turn/smart-turn-v3.2-cpu.onnx")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--grace-ms", type=int, default=2000)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--min-silence-ms", type=int, default=500)
    parser.add_argument("--policies", default="silence,smart-turn")
    parser.add_argument("--out", default="out/turn_policy_eval.json")
    args = parser.parse_args()

    root = Path(args.fixtures)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    report = asyncio.run(run_all(args, manifest))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v["summary"] for k, v in report["policies"].items()}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
