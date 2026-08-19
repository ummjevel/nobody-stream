"""ASR 백엔드 A/B: fixture 전사 + CER 계산 (실험 후보 B 품질 게이트).

두 백엔드가 서로 다른 venv 에 살기 때문에(whisper=~/venvs/stream 또는 ~/venvs/cosy,
nemotron=~/venvs/nemo) 한 프로세스에서 둘 다 돌릴 수 없다. 그래서

    transcribe  : 백엔드 하나로 fixture 전부를 전사해 JSON 으로 떨군다
    report      : 두 JSON 을 읽어 CER 을 비교하고 헌장 게이트를 판정한다

로 분리했다. 오케스트레이션은 scripts/local/asr_ab_wsl.sh 가 한다.

CER 은 코퍼스 단위(전체 편집거리 합 / 전체 정답 길이 합)로 낸다. 발화별 CER 의
평균을 내면 짧은 발화가 과대 대표된다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

CHUNK_MS = 100  # 마이크 입력 흉내: 100ms 단위로 흘려 넣는다 (asr_smoke 와 동일)


def normalize(text: str) -> str:
    """CER 비교용 정규화: 공백/문장부호 제거 + NFC.

    두 모델의 문장부호 습관이 다르다(Nemotron 은 punctuation/capitalization 이
    내장, whisper 는 프롬프트에 따라 흔들린다). 문장부호 차이를 인식 오류로
    세면 게이트가 모델 성능이 아니라 서식 취향을 재게 된다.
    """
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if not ch.isspace() and (ch.isalnum() or ch == "%"))


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein 거리 (O(len(hyp)) 메모리). 외부 의존성 없이 쓰려고 직접 구현."""
    if not ref:
        return len(hyp)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h))
            )
        previous = current
    return previous[-1]


def fixture_set(directory: Path) -> list[tuple[str, Path, str]]:
    """정답 전사(.txt)가 있는 WAV 만 CER 세트로 삼는다.

    vad_ko/barge_in_ko 처럼 무음을 이어 붙여 만든 파생 fixture 는 정답이 없으므로
    자동으로 빠진다.
    """
    items = []
    for wav in sorted(directory.glob("*.wav")):
        reference = wav.with_suffix(".txt")
        if reference.exists():
            items.append((wav.stem, wav, reference.read_text(encoding="utf-8").strip()))
    return items


def build_backend(args: argparse.Namespace) -> Any:
    if args.backend == "faster-whisper":
        from nobody_stream.asr import FasterWhisperASR

        return FasterWhisperASR(
            model=args.model or "large-v3-turbo",
            language="ko",
            device=args.device,
            compute_type=args.compute_type,
            # 누적 재전사를 유발하지 않도록 크게 잡는다. 여기서 재는 건 품질이지
            # partial 반응성이 아니다 (그건 동시성 하네스가 잰다).
            partial_interval_s=999.0,
            num_workers=1,
        )
    from nobody_stream.asr import NemotronStreamingASR
    from nobody_stream.asr.nemotron_asr import DEFAULT_MODEL

    return NemotronStreamingASR(
        model=args.model or DEFAULT_MODEL,
        language="ko-KR",
        device=args.device,
        compute_type=args.compute_type,
        num_lookahead_tokens=args.lookahead,
    )


async def transcribe_one(asr: Any, wav_path: Path) -> dict[str, Any]:
    from nobody_stream.core.types import AudioChunk

    with wave.open(str(wav_path), "rb") as wav:
        if wav.getframerate() != 16_000 or wav.getnchannels() != 1:
            raise SystemExit(f"{wav_path}: 16kHz mono 가 아니다 (make_fixtures_wsl.sh 로 재생성)")
        frames_per_chunk = 16_000 * CHUNK_MS // 1000
        pcm_chunks = []
        while data := wav.readframes(frames_per_chunk):
            pcm_chunks.append(data)
        audio_s = wav.getnframes() / wav.getframerate()

    async def audio_stream():
        for data in pcm_chunks:
            yield AudioChunk(data=data, sample_rate=16_000)

    start = time.perf_counter()
    first_partial: float | None = None
    partials = 0
    text = ""
    async for event in asr.stream(audio_stream()):
        if event.is_final:
            text = event.text
        else:
            partials += 1
            if first_partial is None:
                first_partial = time.perf_counter() - start

    return {
        "text": text,
        "partials": partials,
        "first_partial_s": first_partial,
        "wall_s": time.perf_counter() - start,
        "audio_s": audio_s,
    }


async def run_transcribe(args: argparse.Namespace) -> None:
    fixtures = fixture_set(Path(args.fixtures))
    if not fixtures:
        raise SystemExit(
            f"{args.fixtures}: 정답 전사(.txt)가 붙은 WAV 가 없다. "
            "먼저 scripts/local/make_fixtures_wsl.sh 를 돌려라."
        )

    load_start = time.perf_counter()
    asr = build_backend(args)
    load_s = time.perf_counter() - load_start
    print(f"[{args.backend}] model loaded in {load_s:.1f}s (device={args.device})", flush=True)

    results = {}
    for name, wav_path, reference in fixtures:
        record = await transcribe_one(asr, wav_path)
        record["reference"] = reference
        results[name] = record
        print(
            f"  {name:<14} {record['wall_s']:5.2f}s / audio {record['audio_s']:4.1f}s "
            f"partials={record['partials']:>3}  {record['text']}",
            flush=True,
        )

    payload = {
        "backend": args.backend,
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute_type,
        "lookahead": args.lookahead if args.backend == "nemotron" else None,
        "load_s": load_s,
        "results": results,
    }
    write_results(payload, Path(args.out))
    print(f"[{args.backend}] wrote {args.out}", flush=True)


def write_results(payload: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def corpus_cer(records: dict[str, Any]) -> tuple[float, dict[str, float]]:
    total_edits = 0
    total_len = 0
    per_fixture = {}
    for name, record in records.items():
        ref = normalize(record["reference"])
        hyp = normalize(record["text"])
        edits = edit_distance(ref, hyp)
        total_edits += edits
        total_len += len(ref)
        per_fixture[name] = 100.0 * edits / len(ref) if ref else float("nan")
    return (100.0 * total_edits / total_len if total_len else float("nan"), per_fixture)


def run_report(args: argparse.Namespace) -> None:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    shared = [n for n in baseline["results"] if n in candidate["results"]]
    if not shared:
        raise SystemExit("두 결과의 fixture 이름이 하나도 겹치지 않는다")

    base_records = {n: baseline["results"][n] for n in shared}
    cand_records = {n: candidate["results"][n] for n in shared}
    base_cer, base_per = corpus_cer(base_records)
    cand_cer, cand_per = corpus_cer(cand_records)

    label_a = f"{baseline['backend']}({baseline['device']})"
    label_b = f"{candidate['backend']}({candidate['device']})"
    if candidate.get("lookahead") is not None:
        label_b += f" att[56,{candidate['lookahead']}]"

    print("=" * 78)
    print(f"ASR A/B  A={label_a}  B={label_b}  fixtures={len(shared)}")
    print("=" * 78)
    for name in shared:
        print(f"\n[{name}]  CER A={base_per[name]:5.1f}%  B={cand_per[name]:5.1f}%")
        print(f"  ref: {base_records[name]['reference']}")
        print(f"  A  : {base_records[name]['text']}")
        print(f"  B  : {cand_records[name]['text']}")

    print("\n" + "-" * 78)
    print(f"{'metric':<28}{'A':>16}{'B':>16}{'delta':>16}")
    print("-" * 78)
    print(f"{'corpus CER (%)':<28}{base_cer:>16.2f}{cand_cer:>16.2f}{cand_cer - base_cer:>+16.2f}")
    for key, fmt in (("load_s", "{:.1f}"), ):
        print(f"{key:<28}{fmt.format(baseline[key]):>16}{fmt.format(candidate[key]):>16}{'':>16}")
    wall_a = sum(r["wall_s"] for r in base_records.values())
    wall_b = sum(r["wall_s"] for r in cand_records.values())
    part_a = sum(r["partials"] for r in base_records.values())
    part_b = sum(r["partials"] for r in cand_records.values())
    print(f"{'total wall (s)':<28}{wall_a:>16.2f}{wall_b:>16.2f}{wall_b - wall_a:>+16.2f}")
    print(f"{'total partials':<28}{part_a:>16}{part_b:>16}{part_b - part_a:>+16}")
    print("-" * 78)

    delta = cand_cer - base_cer
    verdict = "PASS" if delta <= 2.0 else "FAIL"
    print(
        f"\n품질 게이트 (docs/experiments.md 후보 B): CER 이 기준선 대비 +2.0%p 이내\n"
        f"  {delta:+.2f}%p  →  {verdict}"
    )
    if verdict == "FAIL":
        print("  게이트 탈락. 헌장대로 속도와 무관하게 후보 B 는 탈락이고, 후보 D 로 넘어간다.")
    else:
        print("  게이트 통과. 이제 benchmarks/run_concurrency_bench.py 로 latency 를 잰다.")
    print("\n주의: 위 wall/partials 는 참고값이다. 채택 판정용 asr_final 은 반드시")
    print("      동시성 하네스(--sessions 1,2,4 --warmup, GPU 단독)로 다시 잰다.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="백엔드 하나로 fixture 전부 전사")
    t.add_argument("--backend", choices=["faster-whisper", "nemotron"], required=True)
    t.add_argument("--model", default=None)
    t.add_argument("--device", default="cuda")
    t.add_argument("--compute-type", default="default")
    t.add_argument("--lookahead", type=int, default=3, help="att_context_size [56,N] 의 N")
    t.add_argument("--fixtures", default="fixtures")
    t.add_argument("--out", required=True)

    r = sub.add_parser("report", help="두 전사 결과의 CER 비교")
    r.add_argument("--baseline", required=True)
    r.add_argument("--candidate", required=True)

    args = parser.parse_args()
    if args.command == "transcribe":
        asyncio.run(run_transcribe(args))
    else:
        run_report(args)


if __name__ == "__main__":
    main()
