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

## 전송 계층: 왜 WebSocket인가 (WebRTC 대비)

**결정**: Phase 2~3의 실시간 엔드포인트는 WebSocket. WebRTC는 실제 사용자
클라이언트를 붙이는 시점에 재검토한다.

이 레포는 제품이 아니라 **측정 도구**라서다. 재려는 값이 서버 파이프라인
latency와 동시 세션 스케일인데, WebRTC는 여기에 통제 불가능한 변수를 섞는다.

- **적응형 지터 버퍼가 e2e_response를 오염시킨다.** 20~60ms를 상황에 따라
  가변으로 넣기 때문에, 수치가 나빠졌을 때 파이프라인이 느려진 건지 버퍼가
  늘어난 건지 분리할 수 없다. WebSocket은 "서버가 바이트를 내보낸 시점"이
  그대로 타임스탬프가 된다.
- **부하 테스트 비용.** WebSocket 클라이언트 50개는 루프로 띄우면 되지만,
  WebRTC 피어 50개는 클라이언트마다 미디어 스택이 필요하다 (Phase 3).
- **인프라.** WebSocket은 uvicorn 하나(이미 `[serving]` extra). WebRTC는
  시그널링 + STUN/TURN + 보통 SFU까지.
- **E2E 기준선과의 정합성.** gpt-realtime과 Gemini Live 모두 서버-서버
  경로는 WebSocket이라 전송 계층까지 동일 조건으로 비교된다.

흔한 오해 하나: **WebRTC가 절대적으로 저지연인 것은 아니다.** 깨끗한 망에서는
WebSocket(TCP)이 근소하게 빠르다. WebRTC의 강점은 손실 환경에서의 *일관성*이다.
TCP는 패킷 하나가 유실되면 재전송될 때까지 뒤가 전부 막히고(head-of-line
blocking), 이미 재생 시점이 지난 오디오까지 재전송한다. WebRTC는 늦은 패킷을
버리고 PLC로 메꾼다. LAN/데이터센터에서는 차이가 미미하고, 모바일·와이파이에서
갈린다. 그 밖에 Opus 코덱 협상(raw PCM 256kbps vs Opus 24~32kbps), NAT 통과,
네트워크 핸드오버가 WebRTC 고유 영역이다.

**전송 계층은 세션 뒤에 격리되어 있다.** `VoiceSession.run()`이
`AsyncIterator[AudioChunk]`를 받아 `AudioChunk`를 내보내므로, WebSocket이든
WebRTC(LiveKit/Pipecat transport)든 가장자리 어댑터만 교체하면 되고 세션·
파이프라인 코드는 그대로다.

### 주의: 에코 제거(AEC)와 self-barge-in

AEC는 WebRTC 전용 기능이 아니다. 브라우저는 `getUserMedia({audio:
{echoCancellation: true}})`로 노출하므로 WebSocket 클라이언트도 대체로 받는다.
네이티브 앱을 직접 만들 때만 직접 해결해야 한다.

다만 **현재 `serving/session.py`는 "마이크 입력에 에이전트 목소리가 섞이지
않는다"를 전제한다.** AEC 없이 스피커로 재생하면 에이전트 자기 목소리가 마이크로
돌아와 VAD가 사용자 발화로 오인하고 스스로를 끊는다(self-barge-in). 실클라이언트를
붙일 때 전송 방식과 무관하게 반드시 확인할 것.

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
