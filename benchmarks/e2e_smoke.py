"""Qwen3-Omni (vLLM-Omni) 한국어 E2E 스모크 테스트.

vLLM-Omni 서버(`vllm serve <model> --omni`)에 텍스트 또는 오디오를 보내
텍스트+오디오 스트리밍 응답을 받고, TTFT(첫 텍스트)/TTFA(첫 오디오)를 측정한다.

    python benchmarks/e2e_smoke.py \
        --base-url http://localhost:8091/v1 \
        --text "안녕하세요! 오늘 기분이 어떠세요?" \
        --output results/e2e_smoke.wav

오디오 입력으로 진짜 S2S를 테스트하려면 --audio path/to/16k_mono.wav 를 추가.
결과는 stdout에 JSON으로 출력된다 (sbatch 로그에서 그대로 수집).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

OUTPUT_SAMPLE_RATE = 24_000  # Qwen3-Omni talker 출력


def build_messages(text: str, audio_path: str | None) -> list[dict[str, Any]]:
    if audio_path is None:
        return [{"role": "user", "content": text}]
    audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            ],
        }
    ]


def extract_audio_b64(delta: Any) -> str | None:
    """스트리밍 델타에서 base64 오디오를 최대한 방어적으로 꺼낸다."""
    audio = getattr(delta, "audio", None)
    if audio is None and getattr(delta, "model_extra", None):
        audio = delta.model_extra.get("audio")
    if audio is None:
        return None
    if isinstance(audio, dict):
        return audio.get("data")
    return getattr(audio, "data", None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_OMNI_BASE_URL", "http://localhost:8091/v1"),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("QWEN_OMNI_MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct"),
    )
    parser.add_argument(
        "--text", default="안녕하세요! 오늘 기분이 어떠세요? 한 문장으로 답해 주세요."
    )
    parser.add_argument("--audio", default=None, help="16kHz mono WAV 입력 (S2S 테스트)")
    parser.add_argument("--output", default="results/e2e_smoke.wav")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--sample-rate", type=int, default=OUTPUT_SAMPLE_RATE)
    args = parser.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)

    t_request = time.perf_counter()
    t_first_token: float | None = None
    t_first_audio: float | None = None
    text_parts: list[str] = []
    audio_b64_parts: list[str] = []

    stream = client.chat.completions.create(
        model=args.model,
        messages=build_messages(args.text, args.audio),
        modalities=["text", "audio"],
        max_tokens=args.max_tokens,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta is None:
            continue
        if delta.content:
            if t_first_token is None:
                t_first_token = time.perf_counter()
            text_parts.append(delta.content)
        audio_b64 = extract_audio_b64(delta)
        if audio_b64:
            if t_first_audio is None:
                t_first_audio = time.perf_counter()
            audio_b64_parts.append(audio_b64)
    t_done = time.perf_counter()

    audio_pcm = b"".join(base64.b64decode(part) for part in audio_b64_parts)
    audio_duration = 0.0
    if audio_pcm:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(args.sample_rate)
            wav.writeframes(audio_pcm)
        audio_duration = len(audio_pcm) / 2 / args.sample_rate
        print(f"audio written: {out_path}", file=sys.stderr)
    else:
        print("WARNING: no audio in response (text-only?)", file=sys.stderr)

    result = {
        "model": args.model,
        "input": "audio" if args.audio else "text",
        "agent_text": "".join(text_parts),
        "audio_duration_s": round(audio_duration, 3),
        "latency_s": {
            "ttft": round(t_first_token - t_request, 3) if t_first_token else None,
            "ttfa": round(t_first_audio - t_request, 3) if t_first_audio else None,
            "total": round(t_done - t_request, 3),
        },
    }
    if audio_duration > 0:
        result["latency_s"]["rtf"] = round((t_done - t_request) / audio_duration, 3)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if not audio_b64_parts:
        sys.exit(2)  # sbatch에서 오디오 미출력을 실패로 감지


if __name__ == "__main__":
    main()
