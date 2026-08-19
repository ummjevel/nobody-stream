#!/bin/bash
# 마이크 없이 한국어 fixture 생성 (edge-tts 합성 → 16kHz mono s16le WAV).
# - hello_ko.wav  : cascade/E2E 벤치마크 입력 발화
# - prompt_ko.wav : CosyVoice 3 zero-shot 프롬프트 (다른 화자 목소리) + 전사 txt
set -euo pipefail

UVX=~/.local/bin/uvx
OUT=/mnt/c/Users/zoey/dev/nobody-stream/fixtures
mkdir -p "$OUT" /tmp/fixtures

$UVX edge-tts --voice ko-KR-SunHiNeural \
    --text "안녕하세요, 요즘 밤에 잠들기가 어려운데 좋은 방법이 있을까요?" \
    --write-media /tmp/fixtures/hello_ko.mp3

$UVX edge-tts --voice ko-KR-InJoonNeural \
    --text "저는 차분하고 또렷한 목소리로 이야기하는 것을 좋아합니다. 오늘도 좋은 하루 보내시기 바랍니다." \
    --write-media /tmp/fixtures/prompt_ko.mp3

ffmpeg -y -loglevel error -i /tmp/fixtures/hello_ko.mp3 -ar 16000 -ac 1 -c:a pcm_s16le "$OUT/hello_ko.wav"
ffmpeg -y -loglevel error -i /tmp/fixtures/prompt_ko.mp3 -ar 16000 -ac 1 -c:a pcm_s16le "$OUT/prompt_ko.wav"

printf '저는 차분하고 또렷한 목소리로 이야기하는 것을 좋아합니다. 오늘도 좋은 하루 보내시기 바랍니다.' \
    > "$OUT/prompt_ko.txt"

for f in "$OUT"/hello_ko.wav "$OUT"/prompt_ko.wav; do
    ffprobe -v error -show_entries stream=sample_rate,channels,duration -of csv=p=0 "$f" \
        | xargs echo "$(basename "$f"):"
done
echo "== fixtures ready"
