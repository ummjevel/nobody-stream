"""CosyVoice 3 (Fun-CosyVoice3-0.5B) streaming TTS 어댑터 (Phase 1).

CosyVoice는 pip 패키지가 아니라 레포 체크아웃이 필요하다:

    git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
    pip install -r CosyVoice/requirements.txt
    # PYTHONPATH에 CosyVoice/, CosyVoice/third_party/Matcha-TTS 추가

    from huggingface_hub import snapshot_download
    snapshot_download("FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
                      local_dir="pretrained_models/Fun-CosyVoice3-0.5B")

CosyVoice 3는 zero-shot voice-cloning 기반이라 목소리를 정하는
프롬프트 오디오(prompt_wav, 16kHz 권장)와 그 전사(prompt_text)가 필요하다.

동작: LLM 텍스트 델타를 문장 경계로 모아(text_chunker) 문장마다
`inference_zero_shot(..., stream=True)`를 블로킹 스레드에서 돌리고,
나오는 오디오 조각을 asyncio 큐로 넘겨 AudioChunk로 흘린다.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from nobody_stream.core.interfaces import TTS
from nobody_stream.core.types import AudioChunk
from nobody_stream.tts.text_chunker import split_sentences

_SENTINEL = object()

# CosyVoice3는 prompt_text가 "<instruction><|endofprompt|><전사>" 형식이어야 한다.
# 마커가 없으면 내부 LLM 스레드가 assert로 죽고, 바깥 tts()는 토큰을 영원히
# 기다리며 행이 걸린다 (스레드 간 예외 전파 없음).
_ENDOFPROMPT = "<|endofprompt|>"

# 발화 불가 문자(이모지, 딩벳, 변형 선택자 등). LLM이 섞어 내면 wetext
# 정규화가 빈 입력이 되어 assert로 죽는다.
_UNSPEAKABLE = re.compile(
    r"[\U0001F000-\U0001FBFF\u2190-\u2BFF\uFE0E\uFE0F\u200B-\u200F\u2060*#_`~]"
)


@contextlib.contextmanager
def _vllm_memory_override(fraction: float | None):
    """upstream이 하드코딩한 `gpu_memory_utilization=0.2`를 일시적으로 바꾼다.

    32GB 카드에서는 이 값이 실험을 아예 막는다. Qwen3-8B bf16 가중치만 ~16.4GB라
    서빙 LLM의 몫을 0.2(6.5GB)만큼 줄일 수가 없다 - 가중치 아래로 내려가기 때문이다.
    그런데 CosyVoice가 띄우는 건 0.5B짜리 speech token LLM이라 6.5GB가 필요하지도 않다.

    upstream 코드를 고치는 대신 EngineArgs 생성 시점에만 값을 갈아끼운다.
    None이면 아무것도 하지 않아 upstream 기본값(0.2)이 그대로 쓰인다.
    """
    if fraction is None:
        yield
        return

    import vllm

    original = vllm.EngineArgs

    class _PatchedEngineArgs(original):  # type: ignore[valid-type,misc]
        def __init__(self, *args: object, **kwargs: object) -> None:
            kwargs["gpu_memory_utilization"] = fraction
            super().__init__(*args, **kwargs)

    vllm.EngineArgs = _PatchedEngineArgs
    try:
        yield
    finally:
        vllm.EngineArgs = original


def register_vllm_backend() -> None:
    """vLLM ModelRegistry에 CosyVoice2ForCausalLM 아키텍처를 등록한다.

    upstream `CosyVoice2Model.load_vllm()`은 등록을 하지 않는다. 등록 없이
    엔진을 띄우면 export된 config.json의 `CosyVoice2ForCausalLM`을 vLLM이
    모르는 아키텍처로 보고 죽는다 (`vllm_example.py`가 호출부에서 직접
    register_model 하는 이유). CosyVoice3도 같은 클래스 이름으로 export되므로
    등록 대상은 동일하다.
    """
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
    from vllm import ModelRegistry

    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)


class CosyVoice3TTS(TTS):
    def __init__(
        self,
        model_dir: str,
        prompt_wav: str,
        prompt_text: str,
        fp16: bool = True,
        chunk_timeout_s: float = 120.0,
        load_vllm: bool = False,
        load_trt: bool = False,
        trt_concurrent: int = 1,
        vllm_gpu_memory_utilization: float | None = None,
    ) -> None:
        """가속 스위치는 전부 기본 off — 켜지 않으면 기존 동작과 동일하다.

        - `load_vllm`: speech token을 내는 LLM(Qwen 0.5B)을 vLLM 엔진으로 교체한다.
          최초 1회 `{model_dir}/vllm`으로 가중치를 export하며, 그 뒤로는 재사용한다.
          vLLM 엔진은 `gpu_memory_utilization=0.2`가 upstream에 하드코딩되어 있어
          GPU 메모리를 추가로 선점한다. bistream(생성자 입력) 합성은 불가하지만
          우리 어댑터는 문장 문자열을 넘기므로 영향 없다.
        - `load_trt`: flow-matching decoder(DiT estimator)를 TensorRT 엔진으로 교체한다.
          `{model_dir}/flow.decoder.estimator.{fp16|fp32}.mygpu.plan`이 없으면
          **로드 시점에** onnx→trt 빌드를 시작한다(수 분~수십 분). 측정 오염을 막으려면
          `scripts/local/build_cosy_trt.sh`로 미리 빌드해둔다.
        - `trt_concurrent`: TRT execution context 풀 크기. 동시 세션 수만큼 두어야
          decoder가 직렬화되지 않지만, context 하나마다 GPU 메모리를 더 쓴다.

        주의: `fp16`은 TRT 플랜 파일명과 빌드 정밀도를 동시에 결정한다. upstream은
        CosyVoice3(DiT)의 fp16 TRT 엔진에 성능 문제가 있다고 경고하고 공식 예제도
        `load_trt=True, fp16=False` 조합을 쓴다.
        """
        from cosyvoice.cli.cosyvoice import AutoModel

        if load_vllm:
            register_vllm_backend()

        # AutoModel은 kwargs를 그대로 넘기므로 model_dir이 CosyVoice v1이면
        # load_vllm에서 TypeError가 난다. Fun-CosyVoice3-0.5B 기준으로만 지원한다.
        with _vllm_memory_override(vllm_gpu_memory_utilization if load_vllm else None):
            self.model = AutoModel(
                model_dir=model_dir,
                fp16=fp16,
                load_vllm=load_vllm,
                load_trt=load_trt,
                trt_concurrent=trt_concurrent,
            )
        self.sample_rate: int = self.model.sample_rate
        if _ENDOFPROMPT not in prompt_text:
            prompt_text = f"You are a helpful assistant.{_ENDOFPROMPT}{prompt_text}"
        self.prompt_text = prompt_text
        # 경로 그대로 보관: frontend가 내부에서 16k/24k로 각각 load_wav 한다
        self.prompt_wav = prompt_wav
        self.chunk_timeout_s = chunk_timeout_s

    async def stream(self, text: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        buffer = ""
        async for delta in text:
            buffer += delta
            sentences, buffer = split_sentences(buffer)
            for sentence in sentences:
                async for chunk in self._synthesize(sentence):
                    yield chunk
        if buffer.strip():
            async for chunk in self._synthesize(buffer):
                yield chunk

    async def _synthesize(self, sentence: str) -> AsyncIterator[AudioChunk]:
        sentence = _UNSPEAKABLE.sub("", sentence).strip()
        if not sentence:
            return
        async for chunk in self._synthesize_clean(sentence):
            yield chunk

    async def _synthesize_clean(self, sentence: str) -> AsyncIterator[AudioChunk]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()

        def worker() -> None:
            try:
                # text_frontend=False: wetext 정규화는 zh/en 전용이라 한국어에
                # 이득이 없고 엣지 입력에서 assert로 죽는다 (2026-08-14 실측)
                for out in self.model.inference_zero_shot(
                    sentence, self.prompt_text, self.prompt_wav, stream=True, text_frontend=False
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, out["tts_speech"])
                loop.call_soon_threadsafe(queue.put_nowait, _SENTINEL)
            except BaseException as exc:  # noqa: BLE001 - 스레드 경계 넘어 전달
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        task = loop.run_in_executor(None, worker)
        try:
            while True:
                # CosyVoice 내부 스레드가 죽어도 예외가 안 넘어오는 케이스 방어
                item = await asyncio.wait_for(queue.get(), timeout=self.chunk_timeout_s)
                if item is _SENTINEL:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield AudioChunk(
                    data=self._to_s16le(item),
                    sample_rate=self.sample_rate,
                    # barge-in 시 "어디까지 들렸는지" 계산의 근거가 된다
                    text=sentence,
                )
        finally:
            await task

    @staticmethod
    def _to_s16le(speech: Any) -> bytes:
        # torch.Tensor shape (1, n), float32 [-1, 1] → s16le bytes
        samples = speech.squeeze(0).cpu().numpy()
        return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
