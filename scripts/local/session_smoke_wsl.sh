#!/bin/bash
# VoiceSession barge-in 실컴포넌트 검증 (Silero VAD + whisper + vLLM + CosyVoice3).
#
# 시나리오: 발화1 → (긴 무음, 이 사이에 에이전트가 답변을 시작) → 발화2로 끼어들기
# 기대: 두 번째 발화에서 barge-in 1회, 히스토리에는 실제 재생된 문장까지만.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
COSY=~/CosyVoice
cd "$REPO"

# 끼어들기 시나리오 fixture (발화1 + 15s 무음 + 발화2)
if [ ! -f fixtures/barge_in_ko.wav ]; then
    if [ ! -f fixtures/followup_ko.wav ]; then
        ~/.local/bin/uvx edge-tts --voice ko-KR-SunHiNeural \
            --text "아니요, 그것 말고 다른 방법은 없을까요?" \
            --write-media /tmp/followup_ko.mp3
        ffmpeg -y -loglevel error -i /tmp/followup_ko.mp3 \
            -ar 16000 -ac 1 -c:a pcm_s16le fixtures/followup_ko.wav
    fi
    ffmpeg -y -loglevel error \
        -f lavfi -t 1.0 -i anullsrc=r=16000:cl=mono \
        -i fixtures/hello_ko.wav \
        -f lavfi -t 15.0 -i anullsrc=r=16000:cl=mono \
        -i fixtures/followup_ko.wav \
        -f lavfi -t 1.5 -i anullsrc=r=16000:cl=mono \
        -filter_complex '[0][1][2][3][4]concat=n=5:v=0:a=1' \
        -ar 16000 -ac 1 -c:a pcm_s16le fixtures/barge_in_ko.wav
    echo "created fixtures/barge_in_ko.wav"
fi

export PYTHONPATH="$REPO/src:$COSY:$COSY/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}"

exec ~/venvs/cosy/bin/python - <<'EOF'
import asyncio
import os
import time
import wave
from pathlib import Path

from nobody_stream.asr import FasterWhisperASR
from nobody_stream.core.types import AudioChunk
from nobody_stream.llm import VLLMClient
from nobody_stream.pipeline import CascadePipeline
from nobody_stream.serving import VoiceSession
from nobody_stream.tts.cosyvoice3 import CosyVoice3TTS
from nobody_stream.vad import SileroVAD

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:6.2f}s] {msg}", flush=True)


async def mic(path):
    """마이크 흉내: 100ms 청크를 실시간 간격으로 공급."""
    with wave.open(path, "rb") as wav:
        while data := wav.readframes(1600):
            yield AudioChunk(data=data, sample_rate=16_000)
            await asyncio.sleep(0.1)


async def main():
    pipeline = CascadePipeline(
        asr=FasterWhisperASR(
            model="large-v3-turbo",
            device="cpu",
            compute_type="int8",
            # 세션 검증에서는 partial이 필요 없다 (CPU 재전사가 비싸다)
            partial_interval_s=999,
        ),
        llm=VLLMClient(model="Qwen/Qwen3-8B", max_tokens=200),
        tts=CosyVoice3TTS(
            model_dir=os.environ["COSYVOICE_MODEL_DIR"],
            prompt_wav="fixtures/prompt_ko.wav",
            prompt_text=Path("fixtures/prompt_ko.txt").read_text(encoding="utf-8"),
        ),
    )
    session = VoiceSession(pipeline=pipeline, vad=SileroVAD())
    log("components ready")

    chunks = []
    async for chunk in session.run(mic("fixtures/barge_in_ko.wav")):
        if not chunks or chunks[-1].text != chunk.text:
            log(f"speaking: {chunk.text}")
        chunks.append(chunk)
        await asyncio.sleep(chunk.duration)  # 스피커 재생 흉내 (재생 위치 추적 현실화)

    Path("out").mkdir(exist_ok=True)
    if chunks:
        with wave.open("out/session_out.wav", "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(chunks[0].sample_rate)
            wav.writeframes(b"".join(c.data for c in chunks))

    log(f"turns={session.turns} barge_ins={session.barge_ins} chunks={len(chunks)}")
    print("\n--- history ---")
    for msg in pipeline.history:
        print(f"{msg.role:9s}: {msg.content}")
    print("\nsaved: out/session_out.wav")
    await pipeline.llm.aclose()


asyncio.run(main())
EOF
