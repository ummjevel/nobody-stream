#!/bin/bash
# ctranslate2(faster-whisper)가 이 박스의 Blackwell GPU를 쓸 수 있는지, 그리고
# num_workers가 동시 전사 직렬화를 푸는지 확인한다.
#
# GPU를 쓰려면 ctranslate2가 CUDA 12 런타임 라이브러리를 찾아야 한다:
#   uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
# pip로 설치하면 site-packages 안에 들어가므로 LD_LIBRARY_PATH를 잡아준다.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
VENV=${VENV:-~/venvs/stream}
cd "$REPO"

SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$VENV/bin/python" - <<'EOF'
import asyncio
import time
import wave

from nobody_stream.asr import FasterWhisperASR
from nobody_stream.core.types import AudioChunk


async def audio_stream(path):
    with wave.open(path, "rb") as wav:
        while data := wav.readframes(1600):
            yield AudioChunk(data=data, sample_rate=16_000)


async def transcribe_once(asr):
    async for event in asr.stream(audio_stream("fixtures/hello_ko.wav")):
        if event.is_final:
            return event.text


async def probe(device, compute, num_workers):
    label = f"{device}/{compute} workers={num_workers}"
    try:
        t0 = time.perf_counter()
        asr = FasterWhisperASR(
            model="large-v3-turbo", device=device, compute_type=compute,
            partial_interval_s=999, num_workers=num_workers,
        )
        load = time.perf_counter() - t0

        t1 = time.perf_counter()
        text = await transcribe_once(asr)
        single = time.perf_counter() - t1

        t2 = time.perf_counter()
        await asyncio.gather(*(transcribe_once(asr) for _ in range(4)))
        four = time.perf_counter() - t2

        print(f"{label}: load={load:.1f}s single={single:.2f}s "
              f"4-concurrent={four:.2f}s (ratio {four / single:.2f}x)")
        print(f"   text: {text}")
    except Exception as exc:
        print(f"{label}: FAILED — {type(exc).__name__}: {exc}")


async def main():
    await probe("cuda", "float16", 1)
    await probe("cuda", "float16", 4)
    await probe("cpu", "int8", 4)


asyncio.run(main())
EOF
