#!/bin/bash
# 마이크 없이 한국어 fixture 생성 (edge-tts 합성 → 16kHz mono s16le WAV).
# - hello_ko.wav  : cascade/E2E 벤치마크 입력 발화
# - prompt_ko.wav : CosyVoice 3 zero-shot 프롬프트 (다른 화자 목소리) + 전사 txt
# - turn/         : 턴 종료 판정 세트 (완결 10 + 미완결 10, docs/experiments.md 후보 C)
#
#   bash scripts/local/make_fixtures_wsl.sh          # 전부
#   bash scripts/local/make_fixtures_wsl.sh turn     # 턴 판정 세트만
set -euo pipefail

UVX=~/.local/bin/uvx
UV=~/.local/bin/uv
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)  # 워크트리마다 자기 레포에 쓴다
OUT=$REPO/fixtures
PY=${PYTHON:-~/venvs/stream/bin/python}
WHAT=${1:-all}
mkdir -p "$OUT" /tmp/fixtures

say() {  # say <voice> <text> <out.wav>
    $UVX edge-tts --voice "$1" --text "$2" --write-media /tmp/fixtures/_say.mp3 >/dev/null
    ffmpeg -y -loglevel error -i /tmp/fixtures/_say.mp3 -ar 16000 -ac 1 -c:a pcm_s16le "$3"
}

if [ "$WHAT" = all ]; then
    say ko-KR-SunHiNeural \
        "안녕하세요, 요즘 밤에 잠들기가 어려운데 좋은 방법이 있을까요?" "$OUT/hello_ko.wav"
    say ko-KR-InJoonNeural \
        "저는 차분하고 또렷한 목소리로 이야기하는 것을 좋아합니다. 오늘도 좋은 하루 보내시기 바랍니다." \
        "$OUT/prompt_ko.wav"
    printf '저는 차분하고 또렷한 목소리로 이야기하는 것을 좋아합니다. 오늘도 좋은 하루 보내시기 바랍니다.' \
        > "$OUT/prompt_ko.txt"

    for f in "$OUT"/hello_ko.wav "$OUT"/prompt_ko.wav; do
        ffprobe -v error -show_entries stream=sample_rate,channels,duration -of csv=p=0 "$f" \
            | xargs echo "$(basename "$f"):"
    done
fi

# --- 턴 종료 판정 세트 -------------------------------------------------------
# "문장 한가운데서 숨 쉬는" 미완결 발화를 만들려면 단어 경계 시각이 필요해서
# CLI 대신 edge-tts 파이썬 API로 합성한다 (scripts/local/edge_tts_render.py).
# edge-tts는 런타임 의존성이 아니므로 uv 임시 환경에서만 돌린다.
SPECS=$REPO/scripts/local/turn_fixture_specs.json
SEGDIR=/tmp/fixtures/turn_segments
mkdir -p "$SEGDIR"

$UV run --quiet --isolated --python 3.12 --with edge-tts \
    python "$REPO/scripts/local/edge_tts_render.py" --specs "$SPECS" --out "$SEGDIR"

for mp3 in "$SEGDIR"/*.mp3; do
    wav="${mp3%.mp3}.wav"
    [ -f "$wav" ] || ffmpeg -y -loglevel error -i "$mp3" -ar 16000 -ac 1 -c:a pcm_s16le "$wav"
done

$PY "$REPO/scripts/local/make_turn_fixtures.py" \
    --specs "$SPECS" --segments "$SEGDIR" --out "$OUT/turn"

echo "== fixtures ready"
