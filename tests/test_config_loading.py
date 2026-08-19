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
