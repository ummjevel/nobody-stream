"""Qwen3-Omni (vLLM-Omni) E2E S2S 어댑터 (Phase 2).

cascade와 같은 `VoicePipeline` 뒤에 숨겨서 동일한 벤치마크/세션 레이어를 그대로
태운다. 서버는 `scripts/slurm/qwen3_omni_serve.sbatch`로 띄운다:

    vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

cascade와 달리 내부에 ASR/LLM/TTS 경계가 없으므로 TurnMetrics에는
asr_final 같은 중간 지표가 남지 않는다. 대신 llm_first_token(첫 텍스트 델타)과
tts_first_audio(첫 오디오 델타)를 채워 e2e_response를 cascade와 같은 정의로 맞춘다.
"""

from __future__ import annotations

import base64
import io
import os
import wave
from collections.abc import AsyncIterator
from typing import Any

from nobody_stream.core.interfaces import VoicePipeline
from nobody_stream.core.types import AudioChunk, Message
from nobody_stream.metrics.collector import TurnMetrics

# Qwen3-Omni talker 출력 샘플레이트
OUTPUT_SAMPLE_RATE = 24_000


def pcm_to_wav_base64(pcm: bytes, sample_rate: int, channels: int, sample_width: int) -> str:
    """원시 PCM을 WAV 컨테이너로 감싸 base64로 인코딩한다.

    OpenAI 호환 input_audio는 컨테이너 포맷(wav 등)을 요구하므로
    파이프라인의 raw s16le 청크를 그대로 보낼 수 없다.
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return base64.b64encode(buffer.getvalue()).decode()


def extract_audio_b64(delta: Any) -> str | None:
    """스트리밍 델타에서 base64 오디오를 방어적으로 꺼낸다.

    vLLM-Omni의 응답 스키마가 버전에 따라 흔들려서 (message.audio.data /
    model_extra) 양쪽을 모두 시도한다.
    """
    audio = getattr(delta, "audio", None)
    if audio is None:
        extra = getattr(delta, "model_extra", None)
        if extra:
            audio = extra.get("audio")
    if audio is None:
        return None
    if isinstance(audio, dict):
        return audio.get("data")
    return getattr(audio, "data", None)


class QwenOmniPipeline(VoicePipeline):
    """audio in → audio out, 단일 모델."""

    def __init__(
        self,
        model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        base_url: str | None = None,
        api_key: str = "EMPTY",
        system_prompt: str | None = None,
        max_tokens: int = 256,
        output_sample_rate: int = OUTPUT_SAMPLE_RATE,
        chunk_ms: int = 100,
        max_history_turns: int = 4,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.max_tokens = max_tokens
        self.output_sample_rate = output_sample_rate
        self.chunk_ms = chunk_ms
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        # 사람이 읽는 뷰 (세션 레이어/로깅용). 사용자 발화는 모델 내부에서만
        # 전사되므로 자리표시자가 들어간다.
        self.history: list[Message] = []
        # 실제 전송 형식. 사용자 턴은 오디오 그대로 남겨야 다음 턴 문맥이 유지된다
        # (전사 텍스트로 바꾸면 E2E의 장점인 운율/화자 정보가 사라진다).
        self._wire: list[dict[str, Any]] = []
        self.last_turn: TurnMetrics | None = None
        self.client = AsyncOpenAI(
            base_url=base_url or os.environ.get("VLLM_OMNI_BASE_URL", "http://localhost:8091/v1"),
            api_key=api_key,
        )

    async def aclose(self) -> None:
        await self.client.close()

    def truncate(self, spoken_text: str) -> None:
        """barge-in: 실제 재생된 만큼만 assistant 턴으로 남긴다 (cascade와 동일)."""
        if spoken_text.strip():
            self._append_assistant(spoken_text)

    def _append_assistant(self, text: str) -> None:
        self.history.append(Message(role="assistant", content=text))
        self._wire.append({"role": "assistant", "content": text})
        self._trim_history()

    def _trim_history(self) -> None:
        limit = self.max_history_turns * 2
        if len(self._wire) > limit:
            del self._wire[: len(self._wire) - limit]
            del self.history[: len(self.history) - limit]

    async def run(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        metrics = TurnMetrics()
        self.last_turn = metrics

        pcm = bytearray()
        sample_rate, channels, sample_width = 16_000, 1, 2
        async for chunk in audio:
            sample_rate, channels, sample_width = (
                chunk.sample_rate,
                chunk.channels,
                chunk.sample_width,
            )
            pcm.extend(chunk.data)
        if not pcm:
            return

        # cascade와 동일하게 사용자 턴을 먼저 히스토리에 넣는다. 그래야 barge-in으로
        # run()이 잘려도 truncate()가 assistant 쪽만 붙여 짝을 맞출 수 있다.
        self.history.append(Message(role="user", content="[음성 발화]"))
        self._wire.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": pcm_to_wav_base64(
                                bytes(pcm), sample_rate, channels, sample_width
                            ),
                            "format": "wav",
                        },
                    }
                ],
            }
        )
        self._trim_history()

        messages = list(self._wire)
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})

        metrics.mark("llm_request")
        metrics.mark("tts_first_text", metrics.llm_request)
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            modalities=["text", "audio"],
            max_tokens=self.max_tokens,
            stream=True,
        )

        text_parts: list[str] = []
        pending = bytearray()
        chunk_bytes = self.output_sample_rate * self.chunk_ms // 1000 * 2  # s16le mono

        async for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta
            if delta is None:
                continue
            if delta.content:
                if metrics.llm_first_token is None:
                    metrics.mark("llm_first_token")
                metrics.mark("llm_last_token")
                text_parts.append(delta.content)
            audio_b64 = extract_audio_b64(delta)
            if not audio_b64:
                continue
            if metrics.tts_first_audio is None:
                metrics.mark("tts_first_audio")
            pending.extend(base64.b64decode(audio_b64))
            while len(pending) >= chunk_bytes:
                out, pending = bytes(pending[:chunk_bytes]), bytearray(pending[chunk_bytes:])
                metrics.mark("tts_last_audio")
                metrics.audio_duration += len(out) / 2 / self.output_sample_rate
                yield AudioChunk(data=out, sample_rate=self.output_sample_rate)

        if pending:
            metrics.mark("tts_last_audio")
            metrics.audio_duration += len(pending) / 2 / self.output_sample_rate
            yield AudioChunk(data=bytes(pending), sample_rate=self.output_sample_rate)

        self._append_assistant("".join(text_parts))
