#!/bin/bash
# VLLMClient 어댑터 단독 스모크: 한국어 스트리밍 응답 + TTFT 측정.
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
cd "$REPO"
exec ~/venvs/stream/bin/python - <<'EOF'
import asyncio
import time

from nobody_stream.core.types import Message
from nobody_stream.llm import VLLMClient


async def main():
    llm = VLLMClient(model="Qwen/Qwen3-8B", base_url="http://localhost:8000/v1", max_tokens=128)
    messages = [
        Message(role="system", content="당신은 친절한 음성 비서입니다. 한두 문장으로 짧게 답하세요. /no_think"),
        Message(role="user", content="요즘 밤에 잠들기가 어려운데 좋은 방법이 있을까요?"),
    ]
    t0 = time.perf_counter()
    first = None
    parts = []
    async for token in llm.stream(messages):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(token.text)
    total = time.perf_counter() - t0
    print(f"ttft={first:.3f}s total={total:.2f}s tokens~{len(parts)}")
    print("response:", "".join(parts).strip()[:300])


asyncio.run(main())
EOF
