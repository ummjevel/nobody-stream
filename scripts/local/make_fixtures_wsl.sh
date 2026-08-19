#!/bin/bash
# 마이크 없이 한국어 fixture 생성 (edge-tts 합성 → 16kHz mono s16le WAV).
#
# - hello_ko.wav    : cascade/E2E 벤치마크 입력 발화
# - followup_ko.wav : barge-in 시나리오의 두 번째 발화
# - prompt_ko.wav   : CosyVoice 3 zero-shot 프롬프트 (다른 화자 목소리)
# - asr_ko_*.wav    : ASR 품질(CER) 판정용 세트 — 숫자/외래어/고유명사/긴 문장
#
# WAV 옆에 같은 이름의 .txt(정답 전사)를 항상 같이 쓴다. WAV는 gitignore라
# 로컬에서 재생성하지만 .txt는 커밋되므로, 이 스크립트를 고치면 정답도 따라 바뀐다.
# CER 게이트(docs/experiments.md 후보 B)는 이 .txt를 기준으로 매긴다.
set -euo pipefail

UVX=~/.local/bin/uvx
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${OUT:-$REPO/fixtures}
mkdir -p "$OUT" /tmp/fixtures

# name|voice|text
FIXTURES=(
    "hello_ko|ko-KR-SunHiNeural|안녕하세요, 요즘 밤에 잠들기가 어려운데 좋은 방법이 있을까요?"
    "followup_ko|ko-KR-SunHiNeural|아니요, 그것 말고 다른 방법은 없을까요?"
    "prompt_ko|ko-KR-InJoonNeural|저는 차분하고 또렷한 목소리로 이야기하는 것을 좋아합니다. 오늘도 좋은 하루 보내시기 바랍니다."
    "asr_ko_01|ko-KR-SunHiNeural|내일 오후 세 시에 강남역 이번 출구에서 만나기로 했습니다."
    "asr_ko_02|ko-KR-InJoonNeural|이번 분기 매출은 작년 대비 십이 퍼센트 증가했습니다."
    "asr_ko_03|ko-KR-SunHiNeural|스트리밍 서버의 지연 시간을 팔백 밀리초 아래로 낮추는 것이 목표입니다."
    "asr_ko_04|ko-KR-InJoonNeural|김민준 선생님께 전화를 걸어서 예약을 다음 주 화요일로 변경해 주세요."
    "asr_ko_05|ko-KR-SunHiNeural|어제 저녁에 먹은 김치찌개가 조금 짜서 물을 많이 마셨어요."
    "asr_ko_06|ko-KR-InJoonNeural|음성 인식 모델을 파인튜닝하려면 학습 데이터의 품질이 가장 중요합니다."
)

for entry in "${FIXTURES[@]}"; do
    name=${entry%%|*}
    rest=${entry#*|}
    voice=${rest%%|*}
    text=${rest#*|}

    $UVX edge-tts --voice "$voice" --text "$text" --write-media "/tmp/fixtures/$name.mp3"
    ffmpeg -y -loglevel error -i "/tmp/fixtures/$name.mp3" \
        -ar 16000 -ac 1 -c:a pcm_s16le "$OUT/$name.wav"
    printf '%s' "$text" > "$OUT/$name.txt"
done

for f in "$OUT"/*.wav; do
    # 파생 fixture(vad_ko/barge_in_ko)는 정답 전사가 없으므로 CER 세트에서 빠진다
    ffprobe -v error -show_entries stream=sample_rate,channels,duration -of csv=p=0 "$f" \
        | xargs echo "$(basename "$f"):"
done
echo "== fixtures ready: $OUT (${#FIXTURES[@]} utterances + 정답 전사)"
