"""Silero 고정 창 프레이밍 검증 — 임의 크기 청크를 512 샘플 창으로 자르는 로직."""

from __future__ import annotations

from nobody_stream.vad import frame_windows

WINDOW_BYTES = 512 * 2  # 16kHz s16le 기준 한 창


def test_exact_multiple_yields_all_windows() -> None:
    buffer = bytearray(WINDOW_BYTES * 3)
    windows = list(frame_windows(buffer, WINDOW_BYTES))
    assert len(windows) == 3
    assert all(len(w) == WINDOW_BYTES for w in windows)
    assert len(buffer) == 0


def test_remainder_stays_in_buffer() -> None:
    buffer = bytearray(WINDOW_BYTES * 2 + 100)
    windows = list(frame_windows(buffer, WINDOW_BYTES))
    assert len(windows) == 2
    assert len(buffer) == 100


def test_too_short_yields_nothing() -> None:
    buffer = bytearray(WINDOW_BYTES - 1)
    assert list(frame_windows(buffer, WINDOW_BYTES)) == []
    assert len(buffer) == WINDOW_BYTES - 1


def test_accumulated_chunks_frame_without_loss() -> None:
    # 100ms 청크(3200바이트)가 들어와도 창 경계가 어긋나지 않아야 한다
    buffer = bytearray()
    emitted = 0
    for _ in range(10):
        buffer.extend(b"\x01" * 3200)
        emitted += len(list(frame_windows(buffer, WINDOW_BYTES)))
    total_bytes = 10 * 3200
    assert emitted == total_bytes // WINDOW_BYTES
    assert len(buffer) == total_bytes % WINDOW_BYTES
