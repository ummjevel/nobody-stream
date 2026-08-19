#!/bin/bash
# FasterWhisperASR 어댑터 단독 스모크: fixture를 스트리밍 전사해 partial/final 확인.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
cd "$REPO"
exec ~/venvs/stream/bin/python - <<'EOF'
import asyncio
import time
import wave

from nobody_stream.asr import FasterWhisperASR
from nobody_stream.core.types import AudioChunk


async def audio_stream():
    with wave.open("fixtures/hello_ko.wav", "rb") as wav:
        frames = 16_000 // 10  # 100ms
        while data := wav.readframes(frames):
            yield AudioChunk(data=data, sample_rate=16_000)


async def main():
    t0 = time.perf_counter()
    asr = FasterWhisperASR(model="large-v3-turbo", device="cpu", compute_type="int8")
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    async for event in asr.stream(audio_stream()):
        kind = "FINAL  " if event.is_final else "partial"
        print(f"[{time.perf_counter() - t1:6.2f}s] {kind}: {event.text}")


asyncio.run(main())
EOF
