"""고정 오디오 fixture로 단일 턴 latency 측정 (cascade / E2E 공통).

    python benchmarks/run_turn_bench.py --config configs/cascade.yaml \
        --input fixtures/hello_ko.wav --output out/turn_out.wav

    python benchmarks/run_turn_bench.py --config configs/e2e.yaml \
        --input fixtures/hello_ko.wav --output out/e2e_turn.wav

두 트랙 모두 같은 `VoicePipeline` 인터페이스라 같은 지표로 비교된다.
입력: 16kHz mono s16le WAV. 출력: 합성 오디오 WAV + TurnMetrics.summary() JSON(stdout).
config의 ${VAR}는 환경변수로 치환된다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from nobody_stream.config import build_pipeline, load_config
from nobody_stream.core.interfaces import VoicePipeline
from nobody_stream.core.types import AudioChunk

CHUNK_MS = 100

async def _aclose(pipeline: VoicePipeline) -> None:
    """HTTP 클라이언트를 들고 있는 구성요소를 정리한다 (cascade는 llm, e2e는 자신)."""
    for owner in (pipeline, getattr(pipeline, "llm", None)):
        closer = getattr(owner, "aclose", None)
        if closer is not None:
            await closer()


async def wav_stream(path: str) -> AsyncIterator[AudioChunk]:
    with wave.open(path, "rb") as wav:
        if wav.getframerate() != 16_000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(
                f"{path}: expected 16kHz mono s16le, got "
                f"{wav.getframerate()}Hz {wav.getnchannels()}ch {wav.getsampwidth() * 8}bit"
            )
        frames_per_chunk = 16_000 * CHUNK_MS // 1000
        while data := wav.readframes(frames_per_chunk):
            yield AudioChunk(data=data, sample_rate=16_000)
            # 실시간 마이크 입력 흉내: 100ms 청크를 100ms 간격으로 공급
            await asyncio.sleep(CHUNK_MS / 1000)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cascade.yaml")
    parser.add_argument("--input", required=True, help="16kHz mono s16le WAV")
    parser.add_argument("--output", default="out/turn_out.wav")
    parser.add_argument("--realtime", action="store_true", default=True)
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = build_pipeline(config)

    async def input_stream() -> AsyncIterator[AudioChunk]:
        # Phase 1에는 VAD가 없으므로 speech start/end를 입력 스트림 경계로 마킹해
        # asr_final / e2e_response 지표를 살린다.
        async for chunk in wav_stream(args.input):
            if pipeline.last_turn and pipeline.last_turn.speech_start is None:
                pipeline.last_turn.mark("speech_start", chunk.timestamp)
            yield chunk
        if pipeline.last_turn:
            pipeline.last_turn.mark("speech_end")

    out_chunks: list[AudioChunk] = []
    async for chunk in pipeline.run(input_stream()):
        out_chunks.append(chunk)
    await _aclose(pipeline)

    metrics = pipeline.last_turn
    assert metrics is not None

    if out_chunks:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(out_chunks[0].sample_rate)
            wav.writeframes(b"".join(c.data for c in out_chunks))
        print(f"audio written: {out_path} ({metrics.audio_duration:.2f}s)", file=sys.stderr)

    report: dict[str, Any] = {
        "pipeline": config.get("pipeline", "cascade"),
        "user_text": pipeline.history[-2].content if len(pipeline.history) >= 2 else "",
        "agent_text": pipeline.history[-1].content if pipeline.history else "",
        "audio_duration_s": round(metrics.audio_duration, 3),
        "latency_s": {k: round(v, 3) for k, v in metrics.summary().items()},
    }
    # ASR 연산량(전사 호출 횟수 × 오디오 길이) — 헌장 D 후보의 대체 채택 기준.
    # cascade + faster-whisper 일 때만 있다.
    if (stats := getattr(getattr(pipeline, "asr", None), "last_stats", None)) is not None:
        report["asr_compute"] = {"policy": pipeline.asr.policy, **stats.summary()}

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
