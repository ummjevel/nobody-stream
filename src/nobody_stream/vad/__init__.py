"""VAD implementations (Phase 2): Silero VAD."""

from nobody_stream.vad.silero import frame_windows

__all__ = ["SileroVAD", "frame_windows"]


def __getattr__(name: str) -> object:
    # torch/silero-vad는 무거우므로 실제 사용 시점에 로드
    if name == "SileroVAD":
        from nobody_stream.vad.silero import SileroVAD

        return SileroVAD
    raise AttributeError(name)
