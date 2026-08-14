# Research

조사 기준일: 2026-08-14

- [e2e-s2s.md](e2e-s2s.md) — E2E/native S2S 모델: 빅테크 realtime API(OpenAI Realtime/GPT-Live, Gemini Live, Nova Sonic), 오픈소스 모델(Moshi, Qwen3-Omni, GLM-4-Voice, Step-Audio 2 등), 아키텍처 패턴 4분류, 논문/벤치마크(VoiceBench, URO-Bench, Full-Duplex-Bench)
- [cascade-s2s-serving.md](cascade-s2s-serving.md) — Cascade S2S 서빙: 오케스트레이션 프레임워크(Pipecat, LiveKit Agents, TEN), streaming ASR/LLM serving(vLLM/SGLang)/streaming TTS, VAD & turn-taking, latency 지표 정의와 목표치
- [conversational-speech-models.md](conversational-speech-models.md) — Sesame CSM 심층 분석 + 유사 계열(Dia2, Orpheus, Higgs Audio, Llasa, VibeVoice 등): 대화 히스토리(text+audio) 조건화로 문맥 적합 prosody를 만드는 "cascade의 TTS half". 플레인 TTS ↔ conversational TTS ↔ E2E S2S 3계층 포지셔닝과 vLLM 서빙 친화도 분석

## 이 레포 설계에 반영된 핵심 결론

1. **Latency 목표**: voice-to-voice < 800ms 양호, ~500ms 우수 (인간 turn-gap 200–300ms가 이론 상한). → `TurnMetrics.summary()`의 e2e_response 목표선.
2. **Cascade 표준 패턴**: LLM token을 문장 경계로 모아 TTS에 스트리밍 + prefix caching으로 턴마다 TTFT 단축 + VAD/semantic EOU 조합 turn-taking. → `CascadePipeline` 설계 근거.
3. **Barge-in**: 파이프라인 내부가 아닌 세션 레이어에서 task cancel + 미재생 오디오 flush + 실제 재생분만 히스토리 반영. → Phase 2 `serving/` 설계 근거.
4. **Phase 1 후보 스택**: faster-whisper(정확도) 또는 Kyutai STT/Parakeet(true streaming) + vLLM + Kokoro(처리량)/CosyVoice 2(true streaming, 한국어) — TTS 라이선스는 상용 안전권(Apache/MIT) 우선.
5. **E2E 트랙 후보**: full-duplex 데모는 Moshi, 품질·기능 균형은 Qwen3-Omni / Step-Audio 2 mini. 같은 `VoicePipeline` 인터페이스로 감싸 cascade와 동일 벤치마크 비교.
6. **Conversational TTS 중간 계층**: 플레인 TTS와 E2E S2S 사이에 CSM/Dia2류(대화 히스토리 조건화 TTS)가 존재. cascade의 `TTS.stream` 구현체로 그대로 끼울 수 있고(히스토리를 조건으로 추가 전달), 플레인 TTS 대비 prosody 문맥성 vs latency/동시성 트레이드오프가 좋은 벤치마크 비교축이 됨.
