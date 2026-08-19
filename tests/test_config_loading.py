"""config 로딩: 환경변수 치환과 미해결 변수 검출."""

from __future__ import annotations

from pathlib import Path

import pytest

from nobody_stream.config import load_config


def _write(tmp_path: Path, body: str) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_env_var_is_substituted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_BASE_URL", "http://gpu-node:8000/v1")
    path = _write(tmp_path, "llm:\n  base_url: ${TEST_BASE_URL}\n")

    assert load_config(path)["llm"]["base_url"] == "http://gpu-node:8000/v1"


def test_default_is_used_when_env_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_MODEL", raising=False)
    path = _write(tmp_path, "s2s:\n  model: ${TEST_MODEL:-Qwen/Qwen3-Omni-30B-A3B-Instruct}\n")

    assert load_config(path)["s2s"]["model"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def test_env_wins_over_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct-FP8")
    path = _write(tmp_path, "s2s:\n  model: ${TEST_MODEL:-Qwen/Qwen3-Omni-30B-A3B-Instruct}\n")

    assert load_config(path)["s2s"]["model"].endswith("-FP8")


def test_unresolved_variable_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_PROMPT_WAV", raising=False)
    path = _write(tmp_path, "tts:\n  prompt_wav: ${TEST_PROMPT_WAV}\n")

    with pytest.raises(SystemExit, match="TEST_PROMPT_WAV"):
        load_config(path)


def test_shipped_configs_load_with_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # e2e.yaml은 환경변수 없이도(기본값만으로) 로드돼야 한다
    monkeypatch.delenv("VLLM_OMNI_BASE_URL", raising=False)
    monkeypatch.delenv("QWEN_OMNI_MODEL", raising=False)
    config = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "e2e.yaml"))

    assert config["pipeline"] == "e2e"
    assert config["s2s"]["model"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def test_asr_backend_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """backend 키로 whisper/nemotron 어댑터를 갈아끼운다 (실모델은 만들지 않는다)."""
    import nobody_stream.asr as asr_module
    from nobody_stream.config import build_asr

    captured: dict[str, object] = {}

    class Spy:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(asr_module, "NemotronStreamingASR", Spy)
    monkeypatch.setattr(asr_module, "FasterWhisperASR", Spy)

    build_asr({"backend": "nemotron", "att_context_size": [56, 6], "device": "cuda"})
    assert captured["att_context_size"] == [56, 6]
    assert captured["language"] == "ko-KR"  # whisper의 "ko"와 기본값이 다르다
    assert captured["model"] == "nvidia/nemotron-3.5-asr-streaming-0.6b"
    assert captured["partial_interval_s"] == 0.0  # 재전사가 없어 partial이 공짜다

    captured.clear()
    build_asr({"backend": "faster-whisper", "model": "large-v3-turbo"})
    assert captured["language"] == "ko"
    assert captured["partial_interval_s"] == 1.0


def test_unknown_asr_backend_fails_loudly() -> None:
    from nobody_stream.config import build_asr

    with pytest.raises(ValueError, match="unknown asr backend: whisper-cpp"):
        build_asr({"backend": "whisper-cpp", "model": "x"})


def test_cascade_config_still_selects_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    # nemotron 블록은 주석 처리된 상태여야 한다 — 기준선 구성이 바뀌면 헌장이 깨진다
    for name in ("COSYVOICE_MODEL_DIR", "COSYVOICE_PROMPT_WAV", "COSYVOICE_PROMPT_TEXT"):
        monkeypatch.setenv(name, "x")
    config = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "cascade.yaml"))

    assert config["asr"]["backend"] == "faster-whisper"
    assert "att_context_size" not in config["asr"]
