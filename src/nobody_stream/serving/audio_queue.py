"""에이전트 출력 오디오 버퍼 + 재생 위치 추적 (Phase 2).

barge-in이 일어나면 아직 재생되지 않은 오디오를 버리고, 실제로 나간 만큼만
히스토리에 남겨야 한다. 그러려면 "어디까지 나갔는가"를 큐가 알고 있어야 한다.

재생 시점은 서버가 청크를 내보낸 시점으로 근사한다. 클라이언트 버퍼에 쌓였다가
재생되므로 실제보다 앞서지만, ack 프로토콜 없이 서버 단독으로 알 수 있는 최선이다.
(Phase 3에서 클라이언트 ack을 붙이면 `mark_played()`로 교체 가능한 구조)
"""

from __future__ import annotations

import asyncio

from nobody_stream.core.types import AudioChunk

_TURN_END = object()


class AudioQueue:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[AudioChunk | object] = asyncio.Queue()
        self._closed = False
        self.played_duration = 0.0
        self._played_texts: list[str] = []

    @property
    def played_text(self) -> str:
        """재생된 청크들의 텍스트.

        한 문장의 오디오는 여러 청크로 나뉘므로, 청크가 하나라도 나갔으면
        그 문장은 (일부라도) 들린 것으로 본다.
        """
        return "".join(self._played_texts)

    def put(self, chunk: AudioChunk) -> None:
        if not self._closed:
            self._queue.put_nowait(chunk)

    def end_turn(self) -> None:
        """현재 턴의 오디오가 끝났음을 표시 (큐 자체는 계속 살아 있다)."""
        if not self._closed:
            self._queue.put_nowait(_TURN_END)

    def close(self) -> None:
        """세션 종료. 대기 중인 get()이 None을 받고 풀린다."""
        self._closed = True
        self._queue.put_nowait(None)

    async def get(self) -> AudioChunk | None:
        """다음 재생할 청크. 세션이 닫히면 None.

        턴 경계(end_turn)는 소비자에게 보이지 않고 그냥 건너뛴다.
        """
        while True:
            item = await self._queue.get()
            if item is None:
                return None
            if item is _TURN_END:
                continue
            assert isinstance(item, AudioChunk)
            self.played_duration += item.duration
            if item.text and (not self._played_texts or self._played_texts[-1] != item.text):
                self._played_texts.append(item.text)
            return item

    def flush(self) -> int:
        """미재생 청크를 버리고 버린 개수를 반환 (barge-in)."""
        dropped = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return dropped
            if item is None:  # close 신호는 보존
                self._queue.put_nowait(None)
                return dropped
            if item is not _TURN_END:
                dropped += 1

    def reset_turn(self) -> None:
        """다음 턴을 위해 재생 추적을 초기화한다."""
        self.played_duration = 0.0
        self._played_texts.clear()
