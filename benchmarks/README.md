# Benchmarks

nobody-flux(Edge)와 동일한 fixture/지표로 돌리는 것이 원칙.

## 지표 (TurnMetrics.summary())

| key | 정의 |
|---|---|
| vad_to_asr_partial | speech start → 첫 ASR partial |
| asr_final | speech end → ASR final |
| llm_ttft | LLM 요청 → 첫 token |
| tts_ttfa | TTS 첫 텍스트 입력 → 첫 audio chunk |
| e2e_response | user speech end → agent 첫 audio (voice-to-voice) |
| rtf | 처리 시간 / 생성 오디오 길이 |

추가로 Phase 3에서: GPU/CPU utilization, memory, concurrent sessions별 p50/p95.

## 예정 스크립트

- `run_turn_bench.py` — 고정 오디오 fixture로 단일 턴 latency 측정
- `run_concurrency_bench.py` — 1/10/50 세션 동시 실행 부하 테스트
