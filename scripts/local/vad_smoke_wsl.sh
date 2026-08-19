#!/bin/bash
# SileroVAD 어댑터 스모크: 무음-발화-무음 fixture에서 speech start/end 검출 확인.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
cd "$REPO"

# 무음이 앞뒤로 붙은 fixture가 없으면 만든다 (start/end 경계 확인용)
if [ ! -f fixtures/vad_ko.wav ]; then
    ffmpeg -y -loglevel error \
        -f lavfi -t 1.0 -i anullsrc=r=16000:cl=mono \
        -i fixtures/hello_ko.wav \
        -f lavfi -t 1.5 -i anullsrc=r=16000:cl=mono \
        -filter_complex '[0][1][2]concat=n=3:v=0:a=1' \
        -ar 16000 -ac 1 -c:a pcm_s16le fixtures/vad_ko.wav
    echo "created fixtures/vad_ko.wav"
fi

exec ~/venvs/stream/bin/python - <<'EOF'
import asyncio
import wave

from nobody_stream.core.types import AudioChunk
from nobody_stream.vad import SileroVAD


async def audio_stream(path):
    with wave.open(path, "rb") as wav:
        frames = 16_000 // 10  # 100ms
        while data := wav.readframes(frames):
            yield AudioChunk(data=data, sample_rate=16_000)


async def main():
    vad = SileroVAD()
    elapsed = 0.0
    events = []

    async def timed_stream():
        nonlocal elapsed
        async for chunk in audio_stream("fixtures/vad_ko.wav"):
            elapsed += chunk.duration
            yield chunk

    async for event in vad.stream(timed_stream()):
        events.append((event.type.value, round(elapsed, 2)))
        print(f"[{elapsed:5.2f}s] {event.type.value}")

    kinds = [k for k, _ in events]
    assert kinds == ["speech_start", "speech_end"], f"unexpected events: {events}"
    start_at = events[0][1]
    end_at = events[1][1]
    # 1.0s 무음 + 5.6s 발화 + 1.5s 무음 구조 (min_silence 500ms만큼 end가 늦다)
    assert 0.7 <= start_at <= 1.5, f"speech_start at {start_at}s, expected ~1.0s"
    assert 6.3 <= end_at <= 7.8, f"speech_end at {end_at}s, expected ~7.1s"
    print("VAD_SMOKE_OK")


asyncio.run(main())
EOF
