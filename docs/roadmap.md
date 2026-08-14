# Roadmap

첫 목표는 "서비스 하나 완성"이 아니라 **S2S serving playground**.
다음달 실제 업무 모델이 무엇이든 빠르게 적응할 수 있는 기반을 만든다.

## Phase 1 — Streaming cascade (단일 세션)

```
Whisper / Faster-Whisper
   ↓ streaming
LLM (vLLM)
   ↓ streaming
TTS
```

- [ ] `asr/`: faster-whisper 기반 chunked streaming ASR (partial + final)
- [ ] `llm/`: vLLM OpenAI-compatible streaming client
- [ ] `tts/`: streaming TTS 1종 (docs/research에서 선정)
- [ ] `CascadePipeline`으로 파일 입력 → 오디오 출력 E2E 동작
- [ ] `TurnMetrics`로 llm_ttft / tts_ttfa / e2e_response 측정 출력

## Phase 2 — Conversational

- [ ] `vad/`: Silero VAD → speech start/end 이벤트
- [ ] barge-in: 사용자 발화 감지 시 진행 중인 LLM/TTS task cancel
- [ ] cancel / truncate: 히스토리에 실제 재생된 부분까지만 반영
- [ ] audio queue: 출력 오디오 버퍼링/재생 위치 추적
- [ ] session state: `serving/`에 WebSocket 세션 + 대화 상태
- [ ] E2E S2S 어댑터 1종 (`s2s/`) — 같은 벤치마크로 cascade와 비교

## Phase 3 — Scale

- [ ] 1 / 10 / 50 concurrent sessions 부하 테스트
- [ ] latency profiling: 세션 수별 TTFT/TTFA/e2e p50/p95
- [ ] GPU utilization / memory 트래킹 (`bench` extra)
- [ ] batching 전략 실험: ASR/TTS batch vs. latency 트레이드오프
- [ ] (선택) autoscaling / 멀티 GPU 시나리오 정리

## nobody-flux와의 관계

- `core/interfaces.py`의 시그니처를 바꿀 때는 양쪽 레포에 동시 반영
- 벤치마크 fixture와 지표 정의 공유 → Edge vs Server 비교 표 작성이 최종 산출물
