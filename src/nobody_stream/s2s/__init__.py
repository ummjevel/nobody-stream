"""E2E S2S 어댑터 (Phase 2): Qwen3-Omni (vLLM-Omni)."""

from nobody_stream.s2s.qwen_omni import extract_audio_b64, pcm_to_wav_base64

__all__ = ["QwenOmniPipeline", "extract_audio_b64", "pcm_to_wav_base64"]


def __getattr__(name: str) -> object:
    # openai 의존성은 실제 사용 시점에 로드
    if name == "QwenOmniPipeline":
        from nobody_stream.s2s.qwen_omni import QwenOmniPipeline

        return QwenOmniPipeline
    raise AttributeError(name)
