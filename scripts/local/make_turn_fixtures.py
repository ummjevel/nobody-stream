"""턴 종료 판정용 한국어 오디오 세트 조립 (docs/experiments.md 후보 C).

edge-tts가 낸 세그먼트 WAV들을 붙여 `fixtures/turn/*.wav` 와 `manifest.json` 을
만든다. `scripts/local/make_fixtures_wsl.sh` 가 호출한다 (단독 실행 대상 아님).

## 세트 구성 — 완결 10 / 미완결 10

    complete_XX          [문장 전체][무음]
        판정 시점(= 발화 종료)에 "끝났다"가 정답.

    incomplete_XX (breath)  [문장 앞부분][숨][이어지는 뒷부분][무음]
        문장을 **통째로 합성한 뒤 단어 경계에서 잘라** 붙인다. 헌장이 말하는
        "중간에 숨을 쉬는" 발화다.

    incomplete_XX (trail)   [앞부분 따로 합성][숨][뒷부분][무음]
        앞부분을 독립 발화로 합성한 것. 헌장의 "말끝을 흐리는" 쪽이다.

두 방식을 섞은 이유는 측정해 보면 결과가 크게 다르기 때문이다. smart-turn은
전사가 아니라 파형을 보므로, TTS가 앞부분에 **종결 억양**을 붙여 읽어버리면
문장이 미완이어도 소리는 끝난 발화다. 어느 쪽이 얼마나 잡히는지 나눠서 볼 수
있어야 "모델이 못 잡는 것"과 "fixture가 그렇게 들리는 것"을 구분할 수 있다.

무음 판정은 파형에서 직접 한다. edge-tts 출력은 앞뒤로 수백 ms 여백이 붙어
있어서, 그대로 두면 ground-truth "실제 발화 종료 시각"이 그만큼 밀린다.
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
# 무음 판정 임계값(정규화 진폭). edge-tts 여백은 완전한 0이 아니라 -60dB 수준이다.
SILENCE_RMS = 0.003
FRAME = 160  # 10ms


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16kHz mono s16le")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)


def trim_silence(samples: np.ndarray) -> np.ndarray:
    """앞뒤 여백을 10ms 프레임 RMS 기준으로 잘라낸다."""
    usable = len(samples) // FRAME * FRAME
    frames = samples[:usable].astype(np.float32).reshape(-1, FRAME) / 32768.0
    loud = np.flatnonzero(np.sqrt((frames**2).mean(axis=1)) > SILENCE_RMS)
    if len(loud) == 0:
        return samples[:0]
    return samples[loud[0] * FRAME : (loud[-1] + 1) * FRAME]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())


def load_parts(spec: dict, seg_dir: Path) -> list[np.ndarray]:
    """spec을 실제 오디오 조각들로 편다.

    mode="breath"면 한 번에 합성한 문장을 단어 경계에서 둘로 자른다.
    자르는 지점은 edge-tts WordBoundary가 알려준 `split_after_words`번째 단어의 끝.
    """
    raw = read_wav(seg_dir / f"{spec['id']}_0.wav")
    if spec.get("mode") != "breath":
        return [
            trim_silence(read_wav(seg_dir / f"{spec['id']}_{index}.wav"))
            for index in range(len(spec["parts"]))
        ]

    words = json.loads((seg_dir / f"{spec['id']}_0.json").read_text(encoding="utf-8"))
    index = spec["split_after_words"] - 1
    if index >= len(words) - 1:
        raise ValueError(
            f"{spec['id']}: split_after_words={spec['split_after_words']} > {len(words)} words"
        )
    # 앞 단어의 끝과 다음 단어의 시작 사이 중간에서 자른다 (자음 어택을 살린다)
    cut_s = (words[index]["end_s"] + words[index + 1]["start_s"]) / 2
    cut = int(cut_s * SAMPLE_RATE)
    return [trim_silence(raw[:cut]), trim_silence(raw[cut:])]


def build(spec: dict, seg_dir: Path, out_dir: Path) -> dict:
    """조각들을 이어 붙이고 각 구간의 실제 시각을 기록한다."""
    parts = load_parts(spec, seg_dir)
    pieces: list[np.ndarray] = []
    segments: list[dict] = []
    cursor = 0

    for index, audio in enumerate(parts):
        start = cursor / SAMPLE_RATE
        pieces.append(audio)
        cursor += len(audio)
        segments.append({"start_s": round(start, 3), "end_s": round(cursor / SAMPLE_RATE, 3)})
        if index < len(parts) - 1:
            gap = silence(spec["pause_s"])
            pieces.append(gap)
            cursor += len(gap)

    pieces.append(silence(spec["tail_s"]))
    samples = np.concatenate(pieces)
    wav_path = out_dir / f"{spec['id']}.wav"
    write_wav(wav_path, samples)

    item = {
        "id": spec["id"],
        "wav": wav_path.name,
        "label": spec["label"],
        "mode": spec.get("mode", "single"),
        "text": " ".join(spec["parts"]),
        "segments": segments,
        "duration_s": round(len(samples) / SAMPLE_RATE, 3),
        # 발화 전체가 실제로 끝난 시각. endpoint latency의 기준점이다.
        "true_end_s": segments[-1]["end_s"],
    }
    if spec["label"] == "incomplete":
        # 이 구간 안에서 턴을 커밋하면 사람 말을 자른 것이다 (false interrupt)
        item["hold_from_s"] = segments[0]["end_s"]
        item["hold_until_s"] = segments[1]["start_s"]
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", required=True, help="세그먼트 목록 JSON")
    parser.add_argument("--segments", required=True, help="세그먼트 WAV 디렉터리")
    parser.add_argument("--out", required=True, help="fixtures/turn")
    args = parser.parse_args()

    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [build(spec, Path(args.segments), out_dir) for spec in specs]
    manifest = {
        "sample_rate": SAMPLE_RATE,
        "note": "docs/experiments.md 후보 C 판정 세트. 시각 단위는 초, 파일 시작 기준.",
        "items": items,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    counts: dict[str, int] = {}
    for item in items:
        key = item["label"] if item["label"] == "complete" else f"incomplete/{item['mode']}"
        counts[key] = counts.get(key, 0) + 1
    print(f"turn fixtures: {counts} -> {out_dir}")


if __name__ == "__main__":
    main()
