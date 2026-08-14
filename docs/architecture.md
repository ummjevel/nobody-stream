# Architecture

## 설계 원칙

1. **nobody-flux(Edge)와 인터페이스 동일 유지.** `ASR/LLM/TTS/VoicePipeline`의
   async streaming 시그니처를 두 레포에서 똑같이 가져간다. 같은 벤치마크를
   양쪽에서 돌려 "동일한 realtime voice-agent architecture를 Edge와 Server에서
   각각 어떻게 설계해야 하는가"를 비교하는 것이 목적.
2. **Cascade와 E2E를 같은 추상화 아래에.** E2E S2S 모델은 내부가 어떻든
   `VoicePipeline.run(audio) -> audio`만 구현하면 벤치마크에 참여할 수 있다.
3. **모든 스테이지는 스트리밍.** 스테이지 사이에 배리어(전체 완료 대기)를 두지
   않는다. LLM token이 나오는 즉시 TTS로 흘려 TTFA를 낮춘다.
4. **측정 우선.** 모든 이벤트에 monotonic timestamp를 붙이고, latency는
   `TurnMetrics`에서 파생 계산한다. 최적화는 측정 이후에.

## 레이어

```
┌─────────────────────────────────────────────┐
│ serving/    WebSocket 서버, 세션, barge-in    │  Phase 2-3
├─────────────────────────────────────────────┤
│ pipeline/   CascadePipeline | E2E adapter    │  Phase 1
├──────────┬──────────┬──────────┬────────────┤
│ vad/     │ asr/     │ llm/     │ tts/       │  구현 교체 가능
├──────────┴──────────┴──────────┴────────────┤
│ core/       interfaces, types, events        │  nobody-flux와 공유되는 계약
│ metrics/    TurnMetrics, resource sampling   │
└─────────────────────────────────────────────┘
```

- `core/` — 순수 파이썬, 무거운 dependency 없음. 이 레이어가 nobody-flux와의 계약.
- 구현 패키지(`vad/ asr/ llm/ tts/ s2s/`)는 각자 optional dependency
  (`pip install -e ".[asr]"` 등)를 가진다. 실험 코드가 늘어나도 코어는 가볍게 유지.
- `serving/`은 파이프라인을 소유하지 않고 세션마다 조립한다. barge-in/cancel은
  파이프라인 내부가 아니라 세션 레이어에서 asyncio task cancellation으로 처리.

## Server 특화 관심사 (nobody-flux와 갈라지는 지점)

| 관심사 | 접근 |
|---|---|
| LLM serving | vLLM (continuous batching, prefix caching, streaming) |
| Concurrency | 세션 = asyncio task 집합, 세션 수 스케일 테스트 (1/10/50) |
| Batching | ASR/TTS의 GPU batch 처리 vs. per-session latency 트레이드오프 |
| KV cache | system prompt / 대화 히스토리 prefix caching |
| 측정 | TTFT/TTFA per session + GPU utilization, 세션 수에 따른 p50/p95 |

## 벤치마크 철학

- 입력: 고정된 오디오 fixture 세트 (동일 파일을 Edge/Server 양쪽에서 사용)
- 출력: `TurnMetrics.summary()` — vad_to_asr_partial, asr_final, llm_ttft,
  tts_ttfa, e2e_response, rtf + 리소스 지표
- 목표선: conversational voice-to-voice < 800ms (docs/research 참고)
