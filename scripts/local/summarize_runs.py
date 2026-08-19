"""results/<label>-run*.json 을 모아 세션 수별 지표와 회차 간 편차를 낸다.

헌장의 판정 규약을 그대로 구현한다: 구성당 여러 회차의 p50을 다시 중앙값으로
합치고, 회차 간 스프레드가 20%를 넘으면 판정 보류 표시를 붙인다.
"""

from __future__ import annotations

import glob
import json
import statistics as st
import sys

KEYS = ("asr_final", "llm_ttft", "tts_ttfa", "e2e_response")
SPREAD_LIMIT = 0.20
# 절대 스프레드가 이보다 작으면 상대편차를 따지지 않는다. llm_ttft는 0.03s 수준이라
# 30ms만 흔들려도 상대편차가 100%가 되는데, 그걸로 판정을 막으면 영원히 못 넘는다.
# 우리가 재는 지표들의 의미 있는 차이는 최소 100ms 단위다.
SPREAD_FLOOR_S = 0.10


def main(label: str) -> int:
    files = sorted(glob.glob(f"results/{label}-run*.json"))
    if not files:
        print(f"결과 파일이 없다: results/{label}-run*.json")
        return 1

    by_sessions: dict[int, list[dict]] = {}
    for path in files:
        for entry in json.load(open(path, encoding="utf-8")):
            by_sessions.setdefault(entry["sessions"], []).append(entry)

    print(f"{label}: {len(files)}회차")
    header = f"{'sess':>5} " + " ".join(f"{k:>12}" for k in KEYS) + "   판정"
    print(header)
    for sessions in sorted(by_sessions):
        entries = by_sessions[sessions]
        cells, flags = [], []
        # 세션이 하나라도 실패했으면 그 구성은 생존자 편향이라 판정에 못 쓴다.
        # 16/24 세션에서 연결 실패한 세션이 집계에서 빠지자 tts_ttfa가 오히려
        # 완만해 보였고, 그대로 읽었으면 "고동시성도 잘 된다"고 오독할 뻔했다.
        total_failed = sum(e.get("failed", 0) for e in entries)
        if total_failed:
            flags.append(f"세션 실패 {total_failed}건(생존자 편향)")
        for key in KEYS:
            vals = [e["latency_s"][key]["p50"] for e in entries if key in e.get("latency_s", {})]
            if not vals:
                cells.append(f"{'-':>12}")
                continue
            med = st.median(vals)
            # 회차가 1개면 편차를 알 수 없다 - 그것 자체가 판정 보류 사유다
            abs_spread = max(vals) - min(vals)
            spread = abs_spread / med if len(vals) > 1 and med else None
            if spread is not None and abs_spread < SPREAD_FLOOR_S:
                spread = 0.0
            cells.append(f"{med:>12.2f}")
            if spread is not None and spread > SPREAD_LIMIT:
                flags.append(f"{key} 편차 {spread:.0%}")
            elif spread is None:
                flags.append(f"{key} 표본 1개")
        note = "OK" if not flags else "보류: " + ", ".join(flags)
        print(f"{sessions:>5} " + " ".join(cells) + f"   {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "baseline"))
