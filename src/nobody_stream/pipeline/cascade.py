"""Cascade S2S pipeline: VAD → ASR → LLM → TTS, fully streaming.

Phase 1 골격. 각 스테이지는 async iterator로 연결되고 TurnMetrics에
타임스탬프를 기록한다. barge-in / cancel / session state는 Phase 2에서
이 파일이 아니라 serving 레이어와 함께 추가한다.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from nobody_stream.core.interfaces import ASR, LLM, TTS, VoicePipeline
from nobody_stream.core.types import AudioChunk, Message
from nobody_stream.metrics.collector import TurnMetrics


class CascadePipeline(VoicePipeline):
    def __init__(
        self,
        asr: ASR,
        llm: LLM,
        tts: TTS,
        # 실측(2026-08-14)에서 기본 프롬프트로는 마크다운 번호 목록이 나왔고,
        # TTS가 "별표 별표 온도 조절"까지 읽으려 든다. 음성 출력임을 명시한다.
        system_prompt: str = (
            "You are a voice assistant. Your reply is read aloud by a "
            "text-to-speech engine, so write it exactly as it should be spoken: "
            "plain sentences only, no markdown, no bullet points, no numbered "
            "lists, no emoji. Keep it to one or two short sentences unless the "
            "user asks for detail. Reply in the language the user speaks."
        ),
    ) -> None:
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.system_prompt = system_prompt
        self.history: list[Message] = []
        self.last_turn: TurnMetrics | None = None

    async def run(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        metrics = TurnMetrics()
        self.last_turn = metrics

        # 1) ASR: 스트리밍으로 partial을 받고 final에서 턴을 확정한다.
        user_text = ""
        async for event in self.asr.stream(audio):
            if metrics.asr_first_partial is None:
                metrics.mark("asr_first_partial", event.timestamp)
            if event.is_final:
                metrics.mark("asr_final", event.timestamp)
                user_text = event.text
        if not user_text:
            return

        # 2) LLM → 3) TTS: token 스트림을 그대로 TTS에 흘려 TTFA를 최소화한다.
        self.history.append(Message(role="user", content=user_text))
        messages = [Message(role="system", content=self.system_prompt), *self.history]

        agent_text_parts: list[str] = []

        async def text_stream() -> AsyncIterator[str]:
            metrics.mark("llm_request")
            async for token in self.llm.stream(messages):
                if metrics.llm_first_token is None:
                    metrics.mark("llm_first_token", token.timestamp)
                metrics.mark("llm_last_token", token.timestamp)
                if metrics.tts_first_text is None:
                    metrics.mark("tts_first_text")
                agent_text_parts.append(token.text)
                yield token.text

        async for chunk in self.tts.stream(text_stream()):
            if metrics.tts_first_audio is None:
                metrics.mark("tts_first_audio", chunk.timestamp)
            metrics.mark("tts_last_audio", chunk.timestamp)
            metrics.audio_duration += chunk.duration
            yield chunk

        self.history.append(Message(role="assistant", content="".join(agent_text_parts)))

    def truncate(self, spoken_text: str) -> None:
        """barge-in으로 run()이 잘렸을 때: 실제 들린 부분만 assistant 턴으로 남긴다.

        run()이 cancel되면 마지막 append가 실행되지 않으므로, 히스토리에는
        user 발화만 남아 있다. 여기서 들린 만큼을 붙여 짝을 맞춘다.
        아무것도 재생되지 않았다면 assistant 턴 자체를 만들지 않는다.
        """
        if spoken_text.strip():
            self.history.append(Message(role="assistant", content=spoken_text))
