"""서버 연결 수용 한계를 층위별로 분리해 확인한다.

동시성 벤치에서 16/24 세션 중 정확히 10개만 붙고 나머지가 ConnectionRefused로
떨어지는데, TCP 백로그 카운터(ListenOverflows/Drops)는 0이었다. 그래서
(1) 생 TCP 연결 (2) WebSocket 핸드셰이크 (3) 연결 간격을 벌린 경우
를 나눠 재서 어느 층에서 막히는지 본다.

인자를 셸 변수로 넘기면 WSL interop이 먹는 일이 잦아 전부 파일 안에 둔다.
"""

import asyncio
import sys

HOST, PORT = "127.0.0.1", 8080
N = 24
HOLD = 3.0


async def raw_one(i: int, stagger: float) -> str:
    if stagger:
        await asyncio.sleep(i * stagger)
    try:
        reader, writer = await asyncio.open_connection(HOST, PORT)
        await asyncio.sleep(HOLD)
        writer.close()
        return "ok"
    except Exception as e:  # noqa: BLE001 - 어떤 실패든 분류가 목적
        return type(e).__name__


async def ws_one(i: int, stagger: float) -> str:
    import websockets

    if stagger:
        await asyncio.sleep(i * stagger)
    try:
        async with websockets.connect(
            f"ws://{HOST}:{PORT}/ws", max_size=None, open_timeout=30
        ):
            await asyncio.sleep(HOLD)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


async def main() -> None:
    for label, fn in (("raw-tcp", raw_one), ("websocket", ws_one)):
        for stagger in (0.0, 0.1):
            res = await asyncio.gather(*(fn(i, stagger) for i in range(N)))
            ok = sum(1 for r in res if r == "ok")
            reasons = {r for r in res if r != "ok"}
            print(f"{label:>10} stagger={stagger:<4} ok={ok:>2}/{N}  {sorted(reasons)}")
            sys.stdout.flush()


asyncio.run(main())
