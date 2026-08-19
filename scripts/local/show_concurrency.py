"""동시성 벤치 결과를 한 화면 표로 요약한다."""

from __future__ import annotations

import argparse
import json

KEYS = ["asr_final", "llm_ttft", "tts_ttfa", "e2e_response", "rtf"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results/concurrency_local.json")
    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as f:
        reports = json.load(f)

    header = f"{'sess':>4} {'ok':>5} " + " ".join(f"{k:>13}" for k in KEYS)
    header += f" {'gpu%':>6} {'vram_gb':>8}"
    print(header)
    print("-" * len(header))
    for report in reports:
        latency = report["latency_s"]
        cells = []
        for key in KEYS:
            stats = latency.get(key)
            cells.append(f"{stats['p50']:>6.2f}/{stats['p95']:<6.2f}" if stats else f"{'-':>13}")
        gpu = report["resources"].get("gpu_util_pct", {})
        vram = report["resources"].get("gpu_mem_used_gb", {})
        print(
            f"{report['sessions']:>4} {report['ok']}/{report['ok'] + report['failed']:<3} "
            + " ".join(cells)
            + f" {gpu.get('max', 0):>6.0f} {vram.get('max', 0):>8.1f}"
        )
    print("\n(각 칸은 p50/p95 초)")


if __name__ == "__main__":
    main()
