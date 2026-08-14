# Cascade S2S (ASR → LLM → TTS) 서빙 기술 조사

> 조사 기준일: 2026-08-14. GitHub stars는 조사 시점 기준 근사치("약")이며, 라이선스는 코드/가중치가 다를 수 있으므로 상용 배포 전 반드시 원본 저장소에서 재확인 필요.

---

## 1. Voice Agent Orchestration 프레임워크

### 오픈소스 (stars 순)

| 이름 | 조직 | Stars | 언어 | License | 비고 |
|---|---|---|---|---|---|
| [Pipecat](https://github.com/pipecat-ai/pipecat) | Daily | 약 13.4k | Python | BSD-2-Clause | cascade S2S의 사실상 표준 프레임워크 |
| [LiveKit Agents](https://github.com/livekit/agents) | LiveKit | 약 11.4k | Python (Node.js 별도) | Apache-2.0 | WebRTC SFU 인프라와 통합 |
| [TEN Framework](https://github.com/TEN-framework/ten-framework) | TEN (Agora 계열) | 약 10.9k | C/C++/Go/Python | Apache-2.0 | 저수준·고성능 지향, 자체 VAD/turn detection 모델 보유 |
| [RealtimeVoiceChat](https://github.com/KoljaB/RealtimeVoiceChat) | KoljaB (개인) | 약 3.8k | Python | MIT | 로컬 cascade 스택 레퍼런스 구현 |
| [Vocode (vocode-core)](https://github.com/vocodedev/vocode-core) | Vocode | 약 3.8k | Python | MIT | **2024-11 이후 커밋 없음 — 사실상 유지보수 중단** |

**Pipecat (Daily)**
- 아키텍처: frame 기반 pipeline. 오디오/텍스트/제어 신호가 모두 frame으로 파이프라인을 흐르고, 각 processor(STT, LLM, TTS, VAD 등)가 frame을 변환. `StartInterruptionFrame` 등으로 barge-in 시 다운스트림 frame을 즉시 flush.
- Transport: Daily(WebRTC), SmallWebRTCTransport(P2P), WebSocket, Twilio/Telnyx 전화망, 로컬 오디오.
- VAD/turn-taking: Silero VAD 기본 + 자체 **smart-turn v3** semantic turn detection 모델 (오픈 웨이트).
- 플러그인: ASR(Deepgram, Whisper/faster-whisper, AssemblyAI, Gladia, Riva 등), LLM(OpenAI, Anthropic, Google, Groq, Ollama, 임의 OpenAI-호환 = vLLM/SGLang 연동 가능), TTS(Cartesia, ElevenLabs, Kokoro, Orpheus, XTTS, Piper, Rime 등 30+).
- 특징: 벤더 중립성이 가장 높고 플러그인 생태계가 가장 풍부. 서버 배포는 Pipecat Cloud 또는 self-host.

**LiveKit Agents**
- 아키텍처: LiveKit SFU(WebRTC) room에 agent가 participant로 join하는 구조. `AgentSession`이 VAD → STT → LLM → TTS 파이프라인과 turn-taking state machine을 관리. barge-in은 VAD 발화 감지 시 TTS playout 중단 + LLM generation cancel로 처리하고, 중단 지점까지 재생된 텍스트를 컨텍스트에 반영.
- VAD/turn-taking: Silero VAD + 자체 **turn detector 모델**(SmolLM v2 기반 135M transformer, transcript 기반 EOU 예측, 다국어 버전 제공).
- 플러그인: STT(Deepgram, AssemblyAI, Whisper 계열, Riva...), LLM(OpenAI-호환 전반), TTS(Cartesia, ElevenLabs, Kokoro, Rime...). telephony(SIP) 지원 우수.
- 특징: 대규모 실서비스 트래픽(전화/WebRTC) 운영에 강함. worker/job 디스패치 모델로 수평 확장.

**TEN Framework**
- 아키텍처: extension 그래프 기반 런타임(C 코어). 실시간 멀티모달(음성+비전) 지향.
- 자체 모델: **TEN VAD**(경량 frame-level VAD, Silero 대비 저지연 주장), **TEN Turn Detection**(semantic turn detection).
- Agora RTC와의 통합이 기본이지만 transport 추상화됨.

**Vocode** — telephony 중심 초기 프레임워크. 통합 폭은 넓었으나(ASR: Deepgram/AssemblyAI/Whisper 등, TTS: ElevenLabs/PlayHT/Azure 등) 유지보수가 멈춰 신규 프로젝트에는 비추천.

**RealtimeVoiceChat** — RealtimeSTT(Whisper) + Ollama/OpenAI + RealtimeTTS(Coqui/Kokoro/Orpheus) 조합의 완전 로컬 cascade 데모. dynamic silence 기반 turn detection, WebSocket 스트리밍. 단일 GPU playground 설계 시 참고 가치 높음.

### 상용 (간략)
- **Vapi / Retell AI**: 관리형 voice agent 플랫폼(전화 중심). 오케스트레이션·모델 선택·전화망을 API로 제공. 폐쇄형이지만 latency 대시보드 등 운영 기능이 잘 되어 있어 지표 설계 참고용.
- **Hume EVI (EVI 3)**: 감정 표현에 특화된 speech-to-speech API. E2E에 가까운 speech-language model로, cascade가 아닌 상용 E2E 비교군으로 유용.

---

## 2. Streaming ASR

| 이름 | 조직 | Stars | Streaming 방식 | License | 비고 |
|---|---|---|---|---|---|
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | ggml-org | 약 52.9k | chunked (예제 `stream`, `server` 제공) | MIT | CPU/edge 최강. GPU 서버 서빙엔 비주류 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | SYSTRAN | 약 24.3k | chunked (VAD-gated 세그먼트 재디코딩) | MIT | CTranslate2 기반, Whisper 대비 최대 4배, INT8 양자화 |
| [WhisperX](https://github.com/m-bain/whisperX) | m-bain | 약 23.6k | 비스트리밍 (batch) | BSD-2-Clause | word-level timestamp + diarization. 오프라인 평가/데이터 파이프라인용 |
| [Moonshine](https://github.com/usefulsensors/moonshine) | Useful Sensors | 약 10.8k | true streaming (v2: Ergodic Streaming Encoder) | 저장소별 상이(확인 필요) | 27M~245M, edge/브라우저 특화, 토큰이 발화와 거의 동시 출력 |
| [Kyutai STT](https://github.com/kyutai-labs/delayed-streams-modeling) | Kyutai | 약 3k (DSM repo) | true streaming (Delayed Streams Modeling) | 코드 MIT/Apache-2.0, weights CC-BY-4.0 | 1B(en/fr, delay 0.5s, semantic VAD 내장), 2.6B(en, delay 2.5s). Rust 서버로 L40S에서 batch 64 실시간 처리 |
| NVIDIA Parakeet TDT ([NeMo](https://github.com/NVIDIA/NeMo)) | NVIDIA | (NeMo repo) | true streaming 가능 (TDT/CTC, frame-synchronous) | 모델 CC-BY-4.0 | 0.6B v3: 25개 언어, RTFx 약 3,300 — 처리량 최강. Open ASR Leaderboard 상위 |
| NVIDIA Canary / Canary-Qwen | NVIDIA | (NeMo repo) | 준스트리밍 (chunked) | Canary-Qwen-2.5B: CC-BY | 영어 정확도 리더보드 1위권. LLM decoder라 지연 큼 (RTFx 약 418) |
| NVIDIA Riva | NVIDIA | 상용 SDK | true streaming (gRPC partial/final) | 상용 (NIM) | Parakeet/Canary를 production gRPC 서비스로 패키징. Triton 기반 |

**상용 (간략)**: **Deepgram Nova-3** — WebSocket true streaming, partial ~300ms 미만, 자체 turn detection 통합 모델 **Flux**(2025) 출시. **AssemblyAI Universal-Streaming** — immutable partial transcript(수정 없는 부분 결과)로 voice agent에서 LLM 조기 트리거에 유리, 약 300ms.

**Chunked vs. true streaming**
- **Chunked (pseudo-streaming)**: Whisper 계열. VAD로 발화 구간을 잘라 배치 모델에 반복 투입. partial은 세그먼트 재디코딩으로 생성(whisper_streaming의 LocalAgreement-2처럼 연속 두 번 일치한 prefix만 확정하는 방식). 구현 단순·정확도 높음, 그러나 final latency가 발화 종료 후 모델 1회 추론 시간만큼 추가되고 GPU 부하가 반복 디코딩으로 증가.
- **True streaming**: frame-synchronous decoder(CTC/RNN-T/TDT) 또는 DSM 같은 스트리밍 아키텍처. 고정 지연으로 토큰이 즉시 나오고 partial 안정성이 높음. cascade S2S에서 "ASR final을 기다리지 않고 partial로 LLM prefill을 선시작"하는 최적화가 가능해짐.
- 서빙 관점 권장: **저지연 우선 → Parakeet TDT(Riva/NeMo) 또는 Kyutai STT**, **정확도/다국어 우선 + chunked 허용 → faster-whisper(large-v3-turbo)**.

---

## 3. LLM Serving

| 이름 | 조직 | Stars | License | voice agent 관점 핵심 |
|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | vLLM Project (UC Berkeley 발) | 약 89k | Apache-2.0 | 기본 선택지. OpenAI-호환 SSE 스트리밍 |
| [SGLang](https://github.com/sgl-project/sglang) | LMSYS | 약 31.8k | Apache-2.0 | RadixAttention prefix 캐시 — multi-turn 에이전트에 유리 |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA | 약 11k | Apache-2.0 | 최저 raw latency, FP8/FP4. 빌드·운영 복잡도 높음 |

**voice agent에 중요한 기능별 정리**

- **Continuous batching (in-flight batching)**: 요청 단위가 아닌 iteration 단위 스케줄링으로 동시 세션들을 GPU에 계속 채움. 다중 통화 세션의 기본 전제.
- **PagedAttention** (arXiv:2309.06180): KV cache를 페이지 단위로 관리해 fragmentation 제거 → 동시 세션 수(=동시 통화 수) 극대화.
- **Prefix caching / RadixAttention** (SGLang, arXiv:2312.07104): 시스템 프롬프트 + 누적 대화 이력이 매 턴 반복되는 voice agent에서 **턴마다 prefill을 스킵해 TTFT를 크게 단축**하는 가장 효과적인 기능. vLLM도 automatic prefix caching 지원. prefix 공유가 큰 워크로드에서 SGLang이 최대 6.4배 throughput 우위 보고.
- **Chunked prefill**: 긴 prefill을 쪼개 decode와 같은 배치에 섞음 → 다른 세션의 decode(ITL)가 새 세션의 긴 prefill에 막혀 튀는 현상 방지. **TTS로 흘러가는 토큰 스트림의 jitter를 줄이는 핵심**. `max_num_batched_tokens`를 높이면 TTFT 개선, 낮추면 ITL 개선 — voice에서는 ITL 안정성 쪽으로 튜닝 권장.
- **Speculative decoding** (arXiv:2211.17192): draft 모델/n-gram/EAGLE로 TPOT 2–3배 개선 가능. 단 voice agent는 문장 단위로 TTS에 넘기므로 TTFT·첫 문장 완성 시간이 더 중요.
- **Streaming token output**: 토큰을 문장 경계(문장부호 기준 sentence aggregation)로 모아 TTS에 넘기는 게 cascade의 표준 패턴. 첫 문장이 완성되는 시점이 실질적 TTS 시작점.
- **TTFT 최적화 체크리스트**: 짧은 시스템 프롬프트 + prefix cache, 8B급 모델(H100/A100에서 저동시성 TTFT 약 50–150ms 수준), ASR partial 기반 prefill 선시작(speculative prefill), P/D disaggregation(대규모일 때).
- 참고: sgl-project의 **sglang-omni** 등 realtime(음성) API를 서빙 엔진에 직접 통합하려는 시도가 진행 중.

---

## 4. Streaming TTS

### 오픈소스 (stars 순)

| 이름 | 조직 | Stars | Streaming (TTFA) | License (코드/가중치) | GPU 요구 |
|---|---|---|---|---|---|
| [Coqui TTS (XTTS-v2)](https://github.com/coqui-ai/TTS) | Coqui (아카이브) → [idiap fork](https://github.com/idiap/coqui-ai-TTS) | 약 40k+ | chunk streaming, TTFA 약 200ms | MPL-2.0 / **CPML(비상업)** | 4GB+ VRAM |
| [ChatTTS](https://github.com/2noise/ChatTTS) | 2noise | 약 39k | 제한적 | AGPL-3.0 / CC-BY-NC-4.0 | 중간 | 대화체 특화(중/영), 상용 불가 |
| [Fish Speech / OpenAudio](https://github.com/fishaudio/fish-speech) | Fish Audio | 약 31.6k | streaming 지원 (OpenAudio S1) | Apache-2.0 / CC-BY-NC-SA-4.0 (가중치 비상업) | 4GB+ | zero-shot cloning, 다국어(한국어 포함) |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | Resemble AI | 약 26k | Turbo 변형·서버 구현체로 스트리밍 가능 | **MIT** | 중간 | 블라인드 테스트에서 ElevenLabs 대비 선호도 우위 보고. Multilingual v3 23+ 언어. 출력 watermark(PerTh) 포함 |
| [CosyVoice 2/3](https://github.com/FunAudioLLM/CosyVoice) | Alibaba FunAudioLLM | 약 19k | **true streaming, first-packet 약 150ms** | Apache-2.0 | 중간(0.5B) | Qwen2.5-0.5B 백본 + FSQ + chunk-aware causal flow matching. 다국어(한국어 포함, v3) |
| [Dia](https://github.com/nari-labs/dia) / [Dia2](https://github.com/nari-labs/dia2) | Nari Labs | 약 19.3k | Dia2가 실시간 스트리밍 대화 오디오 지원 | Apache-2.0 | 10GB급(1.6B) | 초사실적 dialogue 생성(웃음 등 비언어 표현) |
| [F5-TTS](https://github.com/SWivid/F5-TTS) | SJTU 등 | 약 14k | 비스트리밍(NAR flow matching), RTF 0.15 | 코드 MIT / 가중치 CC-BY-NC-4.0 | 중간 | 품질·클로닝 우수하나 실시간 대화용 스트리밍 부적합 |
| [Piper](https://github.com/rhasspy/piper) | Rhasspy → OHF-Voice | 약 11.3k | 문장 단위 즉시 (VITS, CPU 실시간) | MIT (후속 piper1-gpl은 GPL) | **CPU only 가능** | 임베디드/저사양 폴백용 |
| [Kokoro](https://github.com/hexgrad/kokoro) | hexgrad | 약 8.4k | 문장/청크 단위, TTFA 매우 낮음 ([Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) 등 스트리밍 서버 다수) | **Apache-2.0** | 82M — T4에서 약 36x RT, CPU도 실시간 | 클로닝 없음(54 프리셋 보이스). 처리량 최강 |
| [MeloTTS](https://github.com/myshell-ai/MeloTTS) | MyShell | 약 7.5k | 비스트리밍이나 CPU 실시간 | MIT | CPU 가능 | 한국어 포함 다국어 |
| [Zonos](https://github.com/Zyphra/Zonos) | Zyphra | 약 7.2k | streaming 지원(hybrid/transformer), RTF 약 2x @4090 | Apache-2.0 | 6GB+ | 44kHz, 감정 제어, cloning |
| [Orpheus](https://github.com/canopyai/Orpheus-TTS) | Canopy Labs | 약 6.3k | **true streaming, 약 200ms (input streaming 시 약 100ms)** | Apache-2.0 | 3B — 24GB급 권장 | Llama-3B 백본 → **vLLM으로 서빙** 가능. 감정 태그 |
| [Kyutai TTS](https://github.com/kyutai-labs/delayed-streams-modeling) | Kyutai | 약 3k (DSM repo) | **true streaming — 텍스트조차 스트리밍 입력** (LLM 토큰 즉시 소비) | MIT·Apache-2.0 / CC-BY-4.0 | 1.6B — L40S에서 batch 32+ | cascade 파이프라인 설계에 가장 이상적인 인터페이스. Rust 서버 제공 |

**서빙 관점 요점**
- **true streaming TTS**(CosyVoice2, Orpheus, Kyutai TTS, Dia2): 텍스트 일부만으로 오디오 청크를 시작 → TTFA 100–200ms. cascade에서 LLM 토큰 스트림과 자연스럽게 파이프라이닝됨.
- **문장 단위 합성**(Kokoro, Piper, MeloTTS): 모델 자체는 비스트리밍이지만 추론이 워낙 빨라 문장 단위로 잘라 넣으면 체감 TTFA가 충분히 낮음. GPU 처리량/동시성은 이 계열이 압도적.
- **동시성 주의**: LLM 백본형 TTS(CosyVoice2/3, Orpheus)는 단일 GPU에서 동시 세션이 늘면 p99가 급격히 나빠지는 사례가 보고됨(CosyVoice issue #1835: RTX 4090에서 concurrency ≥ 4부터 p99 outlier). Orpheus처럼 vLLM 위에 올리거나, Kyutai처럼 배칭 전용 Rust 서버를 쓰는 접근이 서버 스케일에 유리.
- **라이선스 지뢰**: XTTS-v2(CPML), F5-TTS·ChatTTS·Fish Speech 가중치(비상업 계열)는 상용 배포 불가/제약. 상용 안전권은 **Kokoro, Chatterbox, CosyVoice, Orpheus, Piper, MeloTTS, Zonos, Kyutai TTS**.

### 상용 (간략)
- **ElevenLabs Flash v2.5**: 모델 추론 약 75ms, 다국어. 품질 최상급.
- **Cartesia Sonic (Turbo/3)**: SSM(state space model) 아키텍처로 모델 latency 약 40ms — 부하 시에도 안정적.
- **PlayHT (Play 3.0 mini)**: 약 100–190ms, 보이스 다양성/저가.
- Deepgram Aura-2 포함, sub-100ms TTFB를 실질 충족하는 것은 Flash·Sonic 계열.

---

## 5. VAD & Turn-taking

| 이름 | 유형 | Stars/규모 | 특징 | License |
|---|---|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | acoustic VAD | 약 9.9k | 30ms+ 청크당 CPU 1ms 미만, JIT 모델 약 2MB, ONNX 4–5x 가속. 사실상 업계 표준 | MIT |
| WebRTC VAD ([py-webrtcvad](https://github.com/wiseman/py-webrtcvad)) | acoustic VAD (GMM) | — | 초경량이지만 오탐 많음. 레거시/폴백용 | BSD |
| [TEN VAD](https://github.com/TEN-framework/ten-vad) | acoustic VAD | — | frame-level, Silero 대비 저지연·고정밀 주장 | Apache-2.0 |
| [pipecat smart-turn v3](https://github.com/pipecat-ai/smart-turn) ([HF](https://huggingface.co/pipecat-ai/smart-turn-v3)) | semantic turn detection (오디오 native) | — | **transcript 없이 raw waveform(최대 8s)으로 턴 종료 판단**, 다국어(20+), CPU에서 수십 ms 이내 추론, Silero와 병용 설계 | BSD-2-Clause 계열(오픈 웨이트) |
| [LiveKit turn detector (EOU)](https://blog.livekit.io/using-a-transformer-to-improve-end-of-turn-detection) | semantic EOU (텍스트 기반) | 135M | SmolLM v2 기반, 최근 4턴 sliding context, STT partial을 실시간 append하며 종료 확률 예측 | LiveKit Agents 플러그인 |
| TEN Turn Detection | semantic EOU | — | TEN 생태계용 | Apache-2.0 |
| Deepgram Flux | STT+turn detection 통합 (상용) | — | ASR 모델이 turn 이벤트를 직접 방출 | 상용 |

**설계 패턴**
1. **acoustic VAD만**: 고정 silence threshold(예: 500–800ms) → 단순하지만 "생각하며 말 멈춤"에서 조기 개입, 짧게 잡으면 끼어들기 오작동.
2. **VAD + semantic EOU (현 표준)**: Silero가 침묵을 감지하면 semantic 모델이 "문장이 완결됐는가"를 판단해 silence 대기 시간을 동적으로 단축(완결 시 ~200ms)하거나 연장(미완결 시 ~수 초). Pipecat·LiveKit 모두 이 구조.
3. **Barge-in**: 사용자 발화 감지 즉시 TTS playout 중단 + 파이프라인 내 미재생 오디오/미소비 LLM 토큰 flush + 실제 재생된 지점까지만 대화 이력에 반영. 에코 캔슬레이션(AEC)이 안 되면 agent 자기 목소리에 barge-in되므로 transport 레벨 AEC 필수.

---

## 6. Latency 지표와 벤치마크

### 지표 정의

| 지표 | 정의 | 목표(양호) |
|---|---|---|
| VAD detection latency | 발화 시작/종료 → VAD 이벤트 | 청크당 <1ms(연산) + endpoint silence window 200–800ms(정책) |
| ASR partial latency | 발화 중 단어 → partial transcript | 약 300ms 이하 (true streaming) |
| ASR final latency | endpoint 확정 → final transcript | 100–300ms |
| LLM TTFT | 프롬프트 전송 → 첫 토큰 | self-host 8B + prefix cache: 약 50–150ms / hosted API: 200–500ms+ |
| LLM ITL/TPOT | 토큰 간 간격 | TTS 소비 속도보다 빠르면 됨 (약 30–50 tok/s면 충분), jitter 최소화 |
| TTS TTFA(TTFB) | 첫 텍스트 입력 → 첫 오디오 청크 | 75–200ms |
| **Voice-to-voice (TTFAB)** | **사용자 발화 종료 → agent 첫 오디오 재생** | **<800ms 양호, 약 500ms 우수, >1,500ms 대화 붕괴** |
| RTF / RTFx | 합성(또는 인식) 시간 ÷ 오디오 길이 (RTFx는 역수) | TTS RTF < 0.3 권장(스트리밍 여유), ASR RTFx 클수록 동시 세션 ↑ |

- 인간 대화의 turn-gap은 200–300ms — 이것이 이론적 상한 목표.
- 실측 벤치마크: [Openbenchmarks voice-agent-latency](https://openbenchmarks.com/voice-agent-latency)가 실제 전화 기준 TTFAB를 공개(예: Telnyx median 약 1,296ms, ElevenLabs agent p95 약 1,768ms). 즉 상용 스택도 대부분 0.8–2s 구간이며, 잘 튜닝된 self-host cascade는 이를 이길 수 있음.

### 전형적인 cascade 예산 분해 (전화/WebRTC 1턴)

```
endpoint 대기 (VAD+EOU)     150–300ms   ← semantic EOU로 단축하는 구간
ASR final                    50–300ms   ← true streaming이면 하한
LLM TTFT + 첫 문장 완성      100–400ms   ← prefix cache·짧은 프롬프트·문장 조기 flush
TTS TTFA                     75–200ms
네트워크/버퍼/재생            50–200ms
─────────────────────────────────────
합계                        약 425ms–1.4s
```

### GPU 활용·동시성 고려사항
- **LLM**: continuous batching으로 GPU 1장에 수십 세션 공존 가능. 단 배치가 커질수록 ITL 증가 — voice는 throughput보다 p99 ITL SLO로 배치 상한을 정할 것. 대화 세션별 KV cache가 상주하므로 PagedAttention + prefix caching으로 메모리 관리.
- **ASR**: Parakeet급(RTFx 수천)은 CPU/GPU 소량으로 수백 스트림 처리 가능. Whisper chunked 방식은 재디코딩 비용 때문에 스트림당 GPU 비용이 훨씬 큼.
- **TTS**: 파이프라인 전체에서 동시성 병목이 되기 쉬운 구간. Kyutai Rust 서버는 L40S 1장에서 **동시 64 세션, 3x RT** 보고 — 배칭 전용 서버 설계의 벤치마크 기준점으로 유용. LLM 백본 TTS는 vLLM류 엔진 위에 올리는 것이 정석(Orpheus가 대표 사례).
- 파이프라인 각 단계를 독립 서비스(gRPC/WebSocket)로 분리하면 단계별 독립 스케일링이 가능하지만 hop당 네트워크 지연이 누적 — 같은 노드/같은 GPU에 co-locate하는 절충이 playground 규모에선 유리.

---

## 7. 주요 논문 (arXiv)

### Cascade vs. E2E 트레이드오프 / 서베이
| 논문 | arXiv | 비고 |
|---|---|---|
| WavChat: A Survey of Spoken Dialogue Models | 2411.13577 | cascade vs E2E 계보 정리 |
| Recent Advances in Speech Language Models: A Survey | 2410.03751 | SpeechLM 전반 |
| A Survey of Full-Duplex Spoken Dialogue Systems | 2606.19453 | 2026, duplex 아키텍처 계층·상태기계 분류 |

핵심 트레이드오프: cascade는 모듈별 최적화·교체·관측(text가 중간에 존재)이 가능하고 각 단계 SOTA를 조합할 수 있으나 지연이 단계별로 누적되고 paralinguistic 정보(감정·톤)가 텍스트 병목에서 소실됨. E2E는 지연·표현력에서 유리하나 제어·안전성·도구 사용(tool use)·환각 관리가 어려움 — 2024–2026 현재 production 음성 에이전트의 다수는 여전히 cascade.

### E2E / Full-duplex S2S 모델
| 모델 | arXiv |
|---|---|
| dGSLM (duplex 최초 계열) | 2203.16502 |
| Moshi (Kyutai, full-duplex 멀티스트림) | 2410.00037 |
| Mini-Omni / Mini-Omni2 | 2408.16725 / 2410.11190 |
| LLaMA-Omni | 2409.06666 |
| Freeze-Omni (frozen LLM + 음성 어댑터 — cascade↔E2E 중간형) | 2411.00774 |
| GLM-4-Voice | 2412.02612 |
| OmniFlatten | 2410.17799 |
| SyncLLM (Synchronous LLMs, full-duplex) | 2409.15594 |
| Qwen2.5-Omni (Thinker-Talker) | 2503.20215 |
| Hibiki (Kyutai, 스트리밍 음성 번역) | 2502.03382 |

### Streaming ASR / TTS / 서빙 / turn-taking
| 논문 | arXiv |
|---|---|
| Whisper | 2212.04356 |
| Fast Conformer (NVIDIA) | 2305.05084 |
| TDT: Token-and-Duration Transducer (Parakeet TDT 기반) | 2304.06795 |
| Canary (Less is More) | 2406.19674 |
| Moonshine (스트리밍 경량 ASR) | 2410.15608 |
| CosyVoice 2 (streaming TTS, first-packet 150ms) | 2412.10117 |
| CosyVoice 3 | 약 2505.17589 |
| F5-TTS | 2410.06885 |
| XTTS | 2406.04904 |
| vLLM / PagedAttention | 2309.06180 |
| SGLang / RadixAttention | 2312.07104 |
| Speculative decoding | 2211.17192 |
| Semantic end-of-turn detection (Thai, 실시간 voice agent) | 2510.04016 |

---

## 참고 자료
- [Pipecat GitHub](https://github.com/pipecat-ai/pipecat) · [LiveKit Agents 비교 (Gustavo Garcia)](https://medium.com/@ggarciabernardo/realtime-ai-agents-frameworks-bb466ccb2a09) · [RoomKit 프레임워크 비교](https://www.roomkit.live/blog/choosing-the-right-conversational-ai-framework/)
- [smart-turn-v3 (HF)](https://huggingface.co/pipecat-ai/smart-turn-v3) · [LiveKit EOU 블로그](https://blog.livekit.io/using-a-transformer-to-improve-end-of-turn-detection) · [LiveKit turn detection 개요](https://livekit.com/blog/turn-detection-voice-agents-vad-endpointing-model-based-detection) · [Silero VAD](https://github.com/snakers4/silero-vad)
- [Northflank open STT 벤치마크](https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks) · [MarkTechPost 2026 ASR 비교](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/) · [Kyutai delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling/)
- [vLLM Optimization 문서](https://docs.vllm.ai/en/v0.8.2/performance/optimization.html) · [Anatomy of vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm) · [SGLang vs vLLM (particula)](https://particula.tech/blog/sglang-vs-vllm-inference-engine-comparison)
- [CosyVoice 2 논문](https://arxiv.org/html/2412.10117v1) · [CosyVoice2 동시성 이슈 #1835](https://github.com/FunAudioLLM/CosyVoice/issues/1835) · [Chatterbox](https://github.com/resemble-ai/chatterbox) · [Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS) · [OCDevel TTS 비교](https://ocdevel.com/blog/20250720-tts) · [Pinggy self-hosted TTS](https://pinggy.io/blog/best_open_source_self_hosted_text_to_speech_models/)
- [Openbenchmarks voice-agent latency](https://openbenchmarks.com/voice-agent-latency) · [Hamming voice AI latency](https://hamming.ai/resources/voice-ai-latency-whats-fast-whats-slow-how-to-fix-it) · [Twilio core latency 가이드](https://www.twilio.com/en-us/blog/developers/best-practices/guide-core-latency-ai-voice-agents) · [Cartesia vs ElevenLabs](https://burki.dev/blog/41-cartesia-vs-elevenlabs-tts)
- [Awesome Full-Duplex SDM](https://github.com/Ruiqi-Yan/Awesome-Full-Duplex-SDM) · [Full-duplex 서베이](https://arxiv.org/html/2606.19453v1)
