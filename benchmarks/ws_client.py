"""WebSocket 음성 세션 클라이언트 (테스트/벤치마크 공용).

WAV fixture를 실시간 속도로 흘려보내고, 받은 오디오와 이벤트를 모은다.
`run_concurrency_bench.py`가 이걸 N개 동시에 돌린다.
"""

from __future__ import annotations

import asyncio
import json
import time
import wave
from dataclasses import dataclass, field
from typing import Any

CHUNK_MS = 100


@dataclass
class SessionResult:
    events: list[dict[str, Any]] = field(default_factory=list)
    audio: bytearray = field(default_factory=bytearray)
    output_sample_rate: int = 24_000
    wall_time_s: float = 0.0
    error: str | None = None

    @property
    def turn_summaries(self) -> list[dict[str, float]]:
        """정상 종료된 턴들의 latency dict (barge-in으로 잘린 턴 제외)."""
        return [e["latency_s"] for e in self.events if e["type"] == "turn_end" and "latency_s" in e]

    @property
    def audio_duration_s(self) -> float:
        return len(self.audio) / 2 / self.output_sample_rate


def read_wav_chunks(path: str, chunk_ms: int = CHUNK_MS) -> tuple[list[bytes], int]:
    with wave.open(path, "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"{path}: mono s16le WAV가 필요합니다")
        rate = wav.getframerate()
        frames_per_chunk = rate * chunk_ms // 1000
        chunks = []
        while data := wav.readframes(frames_per_chunk):
            chunks.append(data)
        return chunks, rate


async def run_session(
    url: str,
    wav_path: str,
    realtime: bool = True,
    chunk_ms: int = CHUNK_MS,
    idle_timeout_s: float = 180.0,
) -> SessionResult:
    """한 세션을 끝까지 돌리고 결과를 반환한다.

    realtime=False면 오디오를 최대 속도로 밀어넣는다 (서버 처리량 측정용).
    단, VAD가 발화 경계를 실제 시간 기준으로 판단하므로 latency 지표의
    의미는 realtime=True일 때만 현실적이다.
    """
    import websockets

    result = SessionResult()
    chunks, _rate = read_wav_chunks(wav_path, chunk_ms)
    started = time.perf_counter()

    try:
        async with websockets.connect(url, max_size=None) as ws:

            async def feed() -> None:
                for chunk in chunks:
                    await ws.send(chunk)
                    if realtime:
                        await asyncio.sleep(chunk_ms / 1000)
                await ws.send(json.dumps({"type": "stop"}))

            feeder = asyncio.create_task(feed())
            try:
                while True:
                    message = await asyncio.wait_for(ws.recv(), timeout=idle_timeout_s)
                    if isinstance(message, bytes):
                        result.audio.extend(message)
                        continue
                    event = json.loads(message)
                    result.events.append(event)
                    if event["type"] == "ready":
                        result.output_sample_rate = event["output_sample_rate"]
                    elif event["type"] == "session_end":
                        break
                    elif event["type"] == "error":
                        result.error = event["message"]
            finally:
                feeder.cancel()
                try:
                    await feeder
                except (asyncio.CancelledError, Exception):  # noqa: B014 - 종료 경로
                    pass
    except TimeoutError:
        result.error = f"idle timeout after {idle_timeout_s}s"
    except Exception as exc:  # noqa: BLE001 - 벤치마크는 세션 하나가 죽어도 계속된다
        result.error = f"{type(exc).__name__}: {exc}"

    result.wall_time_s = time.perf_counter() - started
    return result


def save_wav(path: str, pcm: bytes, sample_rate: int) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
