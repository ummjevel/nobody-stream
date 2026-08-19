"""YAML 설정 → 파이프라인/VAD 조립.

벤치마크 스크립트와 WebSocket 서버가 같은 설정 파일로 같은 스택을 세울 수
있어야 해서 패키지 안에 둔다. 무거운 구현체는 실제로 만들 때만 import한다.
"""

from __future__ import annotations

import os
import re
from typing import Any

import yaml

from nobody_stream.core.interfaces import VAD, VoicePipeline

# ${VAR} 또는 ${VAR:-기본값}
_ENV_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand_one(match: re.Match[str]) -> str:
    name, default = match.group(1), match.group(2)
    value = os.environ.get(name)
    if value:
        return value
    return default if default is not None else match.group(0)


def _expand_env(obj: object) -> object:
    if isinstance(obj, str):
        return _ENV_VAR.sub(_expand_one, obj)
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return obj


def _find_unresolved(obj: object, path: str = "") -> list[str]:
    if isinstance(obj, str):
        return [f"{path}={obj}"] if "${" in obj else []
    if isinstance(obj, dict):
        return [u for k, v in obj.items() for u in _find_unresolved(v, f"{path}.{k}".lstrip("."))]
    if isinstance(obj, list):
        return [u for i, v in enumerate(obj) for u in _find_unresolved(v, f"{path}[{i}]")]
    return []


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        config = _expand_env(yaml.safe_load(f))
    # 치환 안 된 ${VAR}가 그대로 모델 경로로 넘어가면 한참 뒤에 엉뚱한 곳에서 터진다
    if unresolved := _find_unresolved(config):
        raise SystemExit(f"{path}: 환경변수가 설정되지 않았습니다:\n  " + "\n  ".join(unresolved))
    return config  # type: ignore[return-value]


def build_pipeline(config: dict[str, Any]) -> VoicePipeline:
    kind = config.get("pipeline", "cascade")
    if kind == "e2e":
        return _build_e2e(config)
    if kind == "cascade":
        return _build_cascade(config)
    raise ValueError(f"unknown pipeline: {kind}")


def _build_e2e(config: dict[str, Any]) -> VoicePipeline:
    from nobody_stream.s2s import QwenOmniPipeline

    s2s_cfg = config["s2s"]
    return QwenOmniPipeline(
        model=s2s_cfg["model"],
        base_url=s2s_cfg.get("base_url"),
        max_tokens=s2s_cfg.get("max_tokens", 256),
        output_sample_rate=s2s_cfg.get("output_sample_rate", 24_000),
    )


def _build_cascade(config: dict[str, Any]) -> VoicePipeline:
    from nobody_stream.pipeline import CascadePipeline

    asr_cfg, llm_cfg, tts_cfg = config["asr"], config["llm"], config["tts"]
    return CascadePipeline(
        asr=build_asr(asr_cfg),
        llm=build_llm(llm_cfg),
        tts=build_tts(tts_cfg),
    )


def build_asr(asr_cfg: dict[str, Any]) -> Any:
    backend = asr_cfg.get("backend", "faster-whisper")
    if backend in ("faster-whisper", "faster_whisper", "whisper"):
        return _build_faster_whisper(asr_cfg)
    if backend in ("nemotron", "nemotron-3.5-asr"):
        return _build_nemotron(asr_cfg)
    raise ValueError(f"unknown asr backend: {backend}")


def _build_faster_whisper(asr_cfg: dict[str, Any]) -> Any:
    from nobody_stream.asr import FasterWhisperASR

    return FasterWhisperASR(
        model=asr_cfg["model"],
        language=asr_cfg.get("language", "ko"),
        device=asr_cfg.get("device", "auto"),
        compute_type=asr_cfg.get("compute_type", "default"),
        partial_interval_s=asr_cfg.get("partial_interval_s", 1.0),
        num_workers=asr_cfg.get("num_workers", 1),
    )


def _build_nemotron(asr_cfg: dict[str, Any]) -> Any:
    """Nemotron 3.5 ASR streaming (실험 후보 B).

    language 기본값이 whisper("ko")와 다르다 — 이 모델은 로케일 코드로 프롬프트를
    거는데 prompt_dictionary에 "ko"와 "ko-KR"이 모두 14번으로 들어 있어서 둘 다
    통하지만, 설정 파일에는 모델 카드 표기인 "ko-KR"을 쓴다.
    partial_interval_s 기본값도 다르다: 재전사가 없어 partial이 공짜라 0(청크마다).
    """
    from nobody_stream.asr import NemotronStreamingASR
    from nobody_stream.asr.nemotron_asr import DEFAULT_MODEL

    return NemotronStreamingASR(
        model=asr_cfg.get("model", DEFAULT_MODEL),
        language=asr_cfg.get("language", "ko-KR"),
        device=asr_cfg.get("device", "auto"),
        compute_type=asr_cfg.get("compute_type", "default"),
        num_lookahead_tokens=asr_cfg.get("num_lookahead_tokens", 3),
        att_context_size=asr_cfg.get("att_context_size"),
        partial_interval_s=asr_cfg.get("partial_interval_s", 0.0),
    )


def build_llm(llm_cfg: dict[str, Any]) -> Any:
    from nobody_stream.llm import VLLMClient

    return VLLMClient(
        model=llm_cfg["model"],
        base_url=llm_cfg.get("base_url"),
        max_tokens=llm_cfg.get("max_tokens", 256),
    )


def build_tts(tts_cfg: dict[str, Any]) -> Any:
    from nobody_stream.tts import CosyVoice3TTS

    return CosyVoice3TTS(
        model_dir=tts_cfg["model_dir"],
        prompt_wav=tts_cfg["prompt_wav"],
        prompt_text=tts_cfg["prompt_text"],
        fp16=tts_cfg.get("fp16", True),
    )


def build_vad(config: dict[str, Any]) -> VAD:
    from nobody_stream.vad import SileroVAD

    vad_cfg = config.get("vad", {})
    return SileroVAD(
        threshold=vad_cfg.get("threshold", 0.5),
        sampling_rate=config.get("audio", {}).get("input_sample_rate", 16_000),
        min_silence_duration_ms=vad_cfg.get("min_silence_duration_ms", 500),
    )
