"""edge-tts 합성 + 단어 경계 시각 기록 (uv 임시 환경에서 실행).

    uv run --with edge-tts python scripts/local/edge_tts_render.py \
        --specs ... --out /tmp/fixtures/turn_segments

CLI(`edge-tts --write-subtitles`)는 문장 단위 큐 하나만 주므로 파이썬 API를 쓴다.
`Communicate.stream()`이 WordBoundary 이벤트로 단어별 offset(100ns 단위)을 주는데,
"문장 한가운데서 숨을 쉬는" 미완결 발화를 만들려면 이게 꼭 필요하다.

문장을 통째로 합성한 뒤 단어 경계에서 잘라야 앞부분의 억양이 **이어지는 억양**으로
남는다. 앞부분만 따로 합성하면 TTS가 그것을 하나의 완결된 발화로 읽어서
종결 억양이 붙고, 파형만 보는 모델(smart-turn) 입장에서는 진짜로 끝난 발화가 된다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import edge_tts


async def render(text: str, voice: str, out_mp3: Path) -> list[dict]:
    # edge-tts 7.x 기본값은 SentenceBoundary라 단어 단위를 명시해야 한다
    communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    words: list[dict] = []
    with out_mp3.open("wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                # offset/duration은 100ns 틱이다
                words.append(
                    {
                        "text": chunk["text"],
                        "start_s": chunk["offset"] / 1e7,
                        "end_s": (chunk["offset"] + chunk["duration"]) / 1e7,
                    }
                )
    return words


async def render_all(specs: list[dict], out: Path) -> None:
    for spec in specs:
        for index, part in enumerate(spec["parts"]):
            stem = out / f"{spec['id']}_{index}"
            if stem.with_suffix(".json").exists():
                continue
            words = await render(part, spec["voice"], stem.with_suffix(".mp3"))
            stem.with_suffix(".json").write_text(
                json.dumps(words, ensure_ascii=False), encoding="utf-8"
            )
            print(f"  rendered {stem.name} ({len(words)} words)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    asyncio.run(render_all(specs, out))


if __name__ == "__main__":
    main()
