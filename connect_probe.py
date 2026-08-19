"""서버에 N개 웹소켓을 동시에 열어 몇 개가 붙는지만 본다 (오디오 안 보냄)."""
import asyncio, sys
import websockets

async def one(i, url, hold_s):
    try:
        async with websockets.connect(url, max_size=None, open_timeout=30) as ws:
            await asyncio.sleep(hold_s)
            return ("ok", i)
    except Exception as e:
        return (f"{type(e).__name__}: {e}"[:70], i)

async def main():
    url, n, hold = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    res = await asyncio.gather(*(one(i, url, hold) for i in range(n)))
    ok = sum(1 for r, _ in res if r == "ok")
    print(f"n={n} ok={ok} failed={n-ok}")
    for r, i in res:
        if r != "ok":
            print(f"  [{i}] {r}")

asyncio.run(main())
