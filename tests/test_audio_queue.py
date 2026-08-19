"""AudioQueue: 재생 추적과 barge-in flush 동작 검증."""

from __future__ import annotations

import pytest

from nobody_stream.core.types import AudioChunk
from nobody_stream.serving import AudioQueue


def _chunk(text: str | None = None) -> AudioChunk:
    return AudioChunk(data=b"\x00" * 3200, text=text)  # 100ms @ 16kHz


async def test_get_tracks_played_duration_and_text() -> None:
    queue = AudioQueue()
    queue.put(_chunk("첫 문장."))
    queue.put(_chunk("첫 문장."))
    queue.put(_chunk("둘째 문장."))

    for _ in range(3):
        assert await queue.get() is not None

    assert queue.played_duration == pytest.approx(0.3)
    # 같은 문장의 여러 청크는 한 번만 기록된다
    assert queue.played_text == "첫 문장.둘째 문장."


async def test_flush_drops_only_unplayed() -> None:
    queue = AudioQueue()
    for text in ["A.", "B.", "C."]:
        queue.put(_chunk(text))

    await queue.get()
    dropped = queue.flush()

    assert dropped == 2
    assert queue.played_text == "A."


async def test_close_unblocks_consumer() -> None:
    queue = AudioQueue()
    queue.close()
    assert await queue.get() is None


async def test_flush_preserves_close_signal() -> None:
    queue = AudioQueue()
    queue.put(_chunk("A."))
    queue.close()

    assert queue.flush() == 1
    assert await queue.get() is None


async def test_turn_end_is_invisible_to_consumer() -> None:
    queue = AudioQueue()
    queue.end_turn()
    queue.put(_chunk("A."))

    chunk = await queue.get()
    assert chunk is not None and chunk.text == "A."


async def test_reset_turn_clears_tracking() -> None:
    queue = AudioQueue()
    queue.put(_chunk("A."))
    await queue.get()

    queue.reset_turn()

    assert queue.played_duration == 0.0
    assert queue.played_text == ""
