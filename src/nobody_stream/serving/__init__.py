"""Session/serving layer (Phase 2): turn-taking, barge-in, 출력 오디오 큐."""

from nobody_stream.serving.audio_queue import AudioQueue
from nobody_stream.serving.session import SessionState, VoiceSession

__all__ = ["AudioQueue", "SessionState", "VoiceSession", "create_app"]


def __getattr__(name: str) -> object:
    # fastapi는 [serving] extra라 임포트 시점에 요구하지 않는다
    if name == "create_app":
        from nobody_stream.serving.app import create_app

        return create_app
    raise AttributeError(name)
