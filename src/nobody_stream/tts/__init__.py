"""Streaming TTS implementations (Phase 1): CosyVoice 3 (Fun-CosyVoice3-0.5B)."""

from nobody_stream.tts.text_chunker import split_sentences

__all__ = ["CosyVoice3TTS", "split_sentences"]


def __getattr__(name: str) -> object:
    # CosyVoice3TTS 모듈은 cosyvoice 레포가 PYTHONPATH에 있어야 하므로 lazy load
    if name == "CosyVoice3TTS":
        from nobody_stream.tts.cosyvoice3 import CosyVoice3TTS

        return CosyVoice3TTS
    raise AttributeError(name)
