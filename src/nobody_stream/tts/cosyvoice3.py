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


class CosyVoice3TTS(TTS):
    def __init__(
        self,
        model_dir: str,
        prompt_wav: str,
        prompt_text: str,
        fp16: bool = True,
        chunk_timeout_s: float = 120.0,
    ) -> None:
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=model_dir, fp16=fp16)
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
