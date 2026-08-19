"""Semantic endpointing (턴 종료 판정) 구현체.

무거운 의존성(onnxruntime)은 실제로 만들 때만 import한다 —
`nobody_stream.config.build_turn_detector`가 설정에 따라 조립한다.
"""

from __future__ import annotations

__all__ = ["SmartTurnDetector"]


def __getattr__(name: str) -> object:
    if name == "SmartTurnDetector":
        from nobody_stream.turn.smart_turn import SmartTurnDetector

        return SmartTurnDetector
    raise AttributeError(name)
