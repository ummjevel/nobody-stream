#!/bin/bash
# CosyVoice3TTS 어댑터 단독 스모크 테스트 (WSL2, RTX 5090).
# 문장 스트림 → 오디오 청크가 나오는지, 한국어 음질이 괜찮은지 확인.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
COSY=~/CosyVoice

export PYTHONPATH="$REPO/src:$COSY:$COSY/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}"

cd "$REPO"
exec ~/venvs/cosy/bin/python - <<'EOF'
import asyncio
import faulthandler
import time
import wave
from pathlib import Path

# 행 걸리면 3분 후 전체 스레드 스택을 찍고 종료 (WSL은 py-spy ptrace 불가)
faulthandler.dump_traceback_later(180, exit=True)

from nobody_stream.tts.cosyvoice3 import CosyVoice3TTS
import os


async def text_stream():
    # LLM 토큰 스트림 흉내: 어절 단위 델타
    for delta in ["오늘은 ", "날씨가 ", "맑아서 ", "산책하기 ", "좋겠어요.", " 따뜻하게 ", "입고 ", "나가세요."]:
        await asyncio.sleep(0.05)
        yield delta


async def main():
    t0 = time.perf_counter()
    tts = CosyVoice3TTS(
        model_dir=os.environ["COSYVOICE_MODEL_DIR"],
        prompt_wav="fixtures/prompt_ko.wav",
        prompt_text=Path("fixtures/prompt_ko.txt").read_text(encoding="utf-8"),
    )
    print(f"model loaded in {time.perf_counter() - t0:.1f}s, sample_rate={tts.sample_rate}")

    t1 = time.perf_counter()
    first_audio = None
    chunks = []
    async for chunk in tts.stream(text_stream()):
        if first_audio is None:
            first_audio = time.perf_counter() - t1
        chunks.append(chunk)

    total = time.perf_counter() - t1
    duration = sum(c.duration for c in chunks)
    Path("out").mkdir(exist_ok=True)
    with wave.open("out/tts_smoke.wav", "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(tts.sample_rate)
        wav.writeframes(b"".join(c.data for c in chunks))
    print(f"chunks={len(chunks)} audio={duration:.2f}s ttfa={first_audio:.3f}s "
          f"total={total:.2f}s rtf={total / duration:.3f}")
    print("saved: out/tts_smoke.wav")


asyncio.run(main())
EOF
