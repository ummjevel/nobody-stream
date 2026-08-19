"""CosyVoice3 가속 스위치(load_vllm / load_trt / trt_concurrent)의 파싱과 전달.

실제 모델은 절대 로드하지 않는다. `cosyvoice.cli.cosyvoice.AutoModel` 자리에
호출 인자를 기록하는 fake 를 sys.modules 로 끼워 넣고, 어댑터와 config 가
그 인자를 어떻게 넘기는지만 본다 (docs/experiments.md 후보 A).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from nobody_stream.config import build_tts, load_config


class FakeAutoModel:
    """upstream CosyVoice3 를 대신해 kwargs 만 붙잡아 두는 스텁."""

    last_kwargs: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        FakeAutoModel.last_kwargs = kwargs
        self.sample_rate = 24_000


@pytest.fixture(autouse=True)
def fake_cosyvoice(monkeypatch: pytest.MonkeyPatch) -> None:
    # 어댑터가 __init__ 안에서 import 하므로 sys.modules 주입으로 충분하다
    pkg = ModuleType("cosyvoice")
    cli = ModuleType("cosyvoice.cli")
    module = ModuleType("cosyvoice.cli.cosyvoice")
    module.AutoModel = FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cosyvoice", pkg)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli", cli)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli.cosyvoice", module)
    FakeAutoModel.last_kwargs = {}


def _tts_cfg(**overrides: Any) -> dict[str, Any]:
    cfg = {"model_dir": "/models/Fun-CosyVoice3-0.5B", "prompt_wav": "p.wav", "prompt_text": "안녕"}
    cfg.update(overrides)
    return cfg


def test_defaults_keep_baseline_behaviour() -> None:
    # 설정에 스위치가 없으면 baseline(가속 없음)과 완전히 같은 인자여야 한다
    build_tts(_tts_cfg())

    assert FakeAutoModel.last_kwargs == {
        "model_dir": "/models/Fun-CosyVoice3-0.5B",
        "fp16": True,
        "load_vllm": False,
        "load_trt": False,
        "trt_concurrent": 1,
    }


def test_options_are_forwarded_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # load_vllm=True 면 어댑터가 vLLM ModelRegistry 등록을 먼저 해야 한다
    registered: list[bool] = []
    monkeypatch.setattr(
        "nobody_stream.tts.cosyvoice3.register_vllm_backend",
        lambda: registered.append(True),
    )

    build_tts(_tts_cfg(load_vllm=True, load_trt=True, trt_concurrent=4, fp16=False))

    assert FakeAutoModel.last_kwargs["load_vllm"] is True
    assert FakeAutoModel.last_kwargs["load_trt"] is True
    assert FakeAutoModel.last_kwargs["trt_concurrent"] == 4
    assert FakeAutoModel.last_kwargs["fp16"] is False
    assert registered == [True]


def test_vllm_backend_is_not_registered_when_disabled() -> None:
    # 등록 함수가 vllm 을 import 하므로, 꺼져 있으면 호출조차 되면 안 된다
    # (vllm 없는 venv 에서 baseline 을 못 띄우게 된다)
    build_tts(_tts_cfg(load_trt=True))

    assert FakeAutoModel.last_kwargs["load_vllm"] is False


def test_adapter_accepts_options_directly() -> None:
    from nobody_stream.tts import CosyVoice3TTS

    CosyVoice3TTS(
        model_dir="/models/Fun-CosyVoice3-0.5B",
        prompt_wav="p.wav",
        prompt_text="안녕",
        load_trt=True,
        trt_concurrent=2,
    )

    assert FakeAutoModel.last_kwargs["load_trt"] is True
    assert FakeAutoModel.last_kwargs["trt_concurrent"] == 2


@pytest.mark.parametrize("name", ["cascade.yaml", "cascade.local.yaml"])
def test_shipped_configs_declare_switches_off(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # 헌장의 baseline 은 셋 다 off 로 측정했다. 커밋된 기본값이 그걸 유지해야 한다.
    for var in ("COSYVOICE_MODEL_DIR", "COSYVOICE_PROMPT_WAV", "COSYVOICE_PROMPT_TEXT"):
        monkeypatch.setenv(var, "x")
    config = load_config(str(Path(__file__).resolve().parents[1] / "configs" / name))

    tts_cfg = config["tts"]
    assert tts_cfg["load_vllm"] is False
    assert tts_cfg["load_trt"] is False
    assert tts_cfg["trt_concurrent"] == 1
