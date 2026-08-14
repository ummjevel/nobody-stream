# End-to-End / Native Speech-to-Speech (S2S) 모델 리서치

> 작성일: 2026-08-14. E2E S2S serving playground 설계를 위한 기술 조사 문서.
> "E2E / native S2S"의 정의: 명시적 ASR→LLM→TTS cascade 없이 audio-in → audio-out을 수행하거나, speech token이 LLM backbone에 긴밀히 통합된 모델. GitHub star 수는 2026-08 GitHub API 조회 기준 근사치.

---

## 1. 빅테크 / 프론티어 Realtime Speech 모델

### 1.1 요약 비교

| 서비스 | 조직 | 전송 방식 | 프로토콜 | Barge-in | 아키텍처 특성 |
|---|---|---|---|---|---|
| Realtime API (gpt-realtime → GPT-Realtime-2 → gpt-realtime-2.1/-mini) | OpenAI | WebRTC / WebSocket / SIP | JSON event 기반 (session.update, response.create 등) | 지원 (server VAD + interruption 처리) | Native S2S (중간 STT/TTS 단계 없음) |
| GPT-Live (GPT-Live-1 / -1 mini) | OpenAI | ChatGPT 앱 내장 (iOS/Android/web) | — (제품) | Full-duplex, 항시 청취 | Full-duplex + delegation layer (백그라운드 GPT-5.5) |
| Gemini Live API (2.5 Flash Native Audio → Gemini 3.1 Flash Live) | Google | WebSocket (Live API), Vertex AI GA | BidiGenerateContent event 기반 | 지원 (개선된 barge-in, 소음 환경 대응) | Native audio + half-cascade 두 경로 병행 제공 |
| Nova Sonic → Nova 2 Sonic | Amazon (Bedrock) | HTTP/2 bidirectional streaming | `InvokeModelWithBidirectionalStream`, JSON event 기반 | 지원 (turn-taking controllability) | 단일 모델 S2S, async tool calling |

### 1.2 OpenAI — Realtime API / gpt-realtime 계열

- **연혁**: 2024-10 Realtime API beta (gpt-4o-realtime-preview) → **2025-08 GA + `gpt-realtime` 모델** ([발표](https://openai.com/index/introducing-gpt-realtime/)) → **2026-05 GPT-Realtime-2** (GPT-5급 reasoning, context 32K→128K, 함께 GPT-Realtime-Translate / GPT-Realtime-Whisper 공개) → **2026-07 gpt-realtime-2.1 / 2.1-mini** (p95 latency 25%+ 감소, alphanumeric 인식·interruption 안정성 개선, [TechCrunch](https://techcrunch.com/2026/07/08/openai-releases-new-voice-models-for-more-natural-live-conversations/)).
- **API 설계**: [WebRTC](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/realtime-audio-webrtc)(브라우저/모바일 권장) / [WebSocket](https://platform.openai.com/docs/guides/realtime-websocket)(서버 파이프라인, 전화 ingest) / SIP(전화) 3가지 transport. 24kHz PCM 오디오 스트리밍 + JSON event로 function call, session 갱신, VAD turn 감지 제어. GA와 함께 remote MCP server tool calling, 대화 중 image input 지원.
- **Latency**: peer connection warm-keeping + token endpoint 근접 배치로 first-token latency 약 1.4s → 약 600ms 사례 보고 ([참고](https://www.latent.space/p/realtime-api), [OpenAI 인프라 글](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/)).
- **GPT-Live (2026-07-08)**: half-duplex turn 기반이던 Advanced Voice Mode를 대체하는 **full-duplex** 제품. 말하면서 동시에 청취, "mhmm" 같은 backchannel 생성, 초당 수 회 speak/listen/pause/tool-use 판단. 대화 인터페이스와 무거운 reasoning을 분리하는 delegation layer 구조 ([Introducing GPT-Live](https://openai.com/index/introducing-gpt-live/), [시스템 설계 글](https://openai.com/index/continuous-voice-interaction-with-gpt-live/)). Playground 관점에서 full-duplex UX의 상업적 레퍼런스.

### 1.3 Google — Gemini Live API

- **두 가지 경로**: (1) **Native audio** — 모델 내부 state에서 직접 음성 생성 (`gemini-2.5-flash` native audio 계열), 표현력·자연스러움 우수. (2) **Half-cascade** — audio-in은 native, 출력은 text→TTS (`gemini-live-2.5-flash-preview`, `gemini-2.0-flash-live-001`), 프로덕션 안정성 우선 ([Live API overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api), [Vertex AI native audio 가이드](https://cloud.google.com/blog/topics/developers-practitioners/how-to-use-gemini-live-api-native-audio-in-vertex-ai)).
- **기능**: 자동 VAD, 소음 환경에서도 동작하는 개선된 barge-in, **proactive audio**(단순 VAD를 넘어 응답할지/침묵하며 co-listen할지 모델이 판단), affective dialogue, input/output audio transcription 이벤트.
- **2026 업데이트**: **Gemini 3.1 Flash Live** (2026-03) — 최고 품질 audio 모델, pitch/pace 등 acoustic nuance 인식, 배경 소음 필터링, 90+ 언어, 2.5 Flash Native Audio 대비 latency 감소 ([Google 블로그](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-flash-live/), [모델 문서](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview)). Google I/O 2026에서 Vertex AI Live API GA (production SLA, multi-region failover).

### 1.4 Amazon — Nova Sonic / Nova 2 Sonic

- **Nova Sonic** (2025-04, [발표](https://aws.amazon.com/about-aws/whats-new/2025/04/amazon-nova-sonic-speech-to-speech-conversations-bedrock/)): Bedrock의 단일 모델 S2S. **`InvokeModelWithBidirectionalStream`** API — HTTP/2 기반 persistent bidirectional 연결로 양방향 event 동시 스트리밍. 발화 완료를 기다리지 않는 연속 처리, 구조화된 JSON event로 session lifecycle / audio / tool 제어 ([API 문서](https://docs.aws.amazon.com/nova/latest/userguide/speech-bidirection.html)).
- **Nova 2 Sonic** (2025-12, [발표](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-nova-2-sonic-real-time-conversational-ai)): 다국어 자동 감지/전환, polyglot voice, turn-taking controllability(pause sensitivity 조절), 음성/텍스트 cross-modal 전환, **asynchronous tool calling**, 1M token context.
- SDK: .NET, C++, Java, JS, Kotlin, Ruby, Rust, Swift + experimental Python. [샘플 코드](https://github.com/aws-samples/amazon-nova-samples/tree/main/speech-to-speech).

---

## 2. 오픈소스 / Open-weights E2E S2S 모델

### 2.1 종합 비교표

| 모델 | 조직 | Stars (약) | 아키텍처 (tokenizer / backbone / decoder) | Streaming / Duplex | License |
|---|---|---|---|---|---|
| [Moshi](https://github.com/kyutai-labs/moshi) | Kyutai | 10.9k | Mimi codec (12.5Hz, 1.1kbps) / 7B Temporal Transformer (Helium) + Depth Transformer / Mimi decoder | **Full-duplex**, 이론 160ms·실측 약 200ms | Apache-2.0 (코드), CC-BY 4.0 (weights) |
| [Hibiki](https://github.com/kyutai-labs/hibiki) | Kyutai | 1.5k | Moshi식 multistream, 동시통역(S2ST) 특화 | Streaming 번역 | Apache-2.0 |
| [Unmute](https://github.com/kyutai-labs/unmute) | Kyutai | 1.5k | Kyutai streaming STT + 임의 text LLM + streaming TTS (모듈형, native는 아님) | Streaming, 저지연 cascade | MIT |
| [GLM-4-Voice](https://github.com/zai-org/GLM-4-Voice) | Zhipu (Z.ai) | 3.2k | Whisper encoder + VQ tokenizer (12.5Hz, single codebook) / GLM-4-9B / CosyVoice 기반 flow-matching decoder | Streaming (10개 audio token부터 합성 시작), half-duplex | Apache-2.0 (코드) + Model License (weights) |
| [Qwen2.5-Omni](https://github.com/qwenlm/qwen2.5-omni) | Alibaba Qwen | 4.1k | Whisper식 audio encoder / Thinker(LLM)-Talker(dual-track AR) / 슬라이딩 윈도 DiT + BigVGAN | Streaming (chunked prefill + streaming codec 생성) | Apache-2.0 |
| [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) | Alibaba Qwen | 4.0k | AuT audio encoder (2천만 시간 학습) / MoE Thinker–Talker / multi-codebook + 경량 ConvNet (first-packet 이론 234ms) | Streaming | Apache-2.0 |
| [MiniCPM-o 2.6](https://github.com/OpenBMB/MiniCPM-o) | OpenBMB | 26.2k (MiniCPM-V 저장소 통합 수치) | SigLIP-400M + Whisper-medium encoder / Qwen2.5-7B / ChatTTS-200M 기반 streaming decoder, 총 8B | Streaming, Time-Division Multiplexing으로 omni-stream 처리; MiniCPM-o 4.5는 full-duplex 지향 | Apache-2.0 (코드) + Model License |
| [Mini-Omni](https://github.com/gpt-omni/mini-omni) | gpt-omni (Tsinghua 계열) | 3.6k | Whisper encoder / Qwen2-0.5B / SNAC codec, text-instruct 병렬 audio token 생성 | Streaming 출력 | MIT |
| [Mini-Omni2](https://github.com/gpt-omni/mini-omni2) | gpt-omni | 1.9k | CLIP + Whisper frozen encoder + adapter / Qwen2-0.5B / SNAC | Streaming, semantic interruption (duplex 지향) | MIT |
| [LLaMA-Omni](https://github.com/ictnlp/LLaMA-Omni) | ICT/NLP (CAS) | 3.1k (BayLing-Speech로 개명) | Whisper-large-v3 encoder + adapter / Llama-3.1-8B-Instruct / NAR CTC unit decoder + HiFi-GAN | Streaming (약 226ms 응답 지연 주장) | Apache-2.0 (Llama 3.1 license 종속) |
| [LLaMA-Omni2](https://github.com/ictnlp/LLaMA-Omni2) | ICT/NLP | 0.3k | Whisper encoder / Qwen2.5 (0.5B–14B) / AR streaming TTS decoder (CosyVoice2 기반) + "Read-R-Write" 스케줄 | Streaming | Apache-2.0 (코드) |
| [Freeze-Omni](https://github.com/VITA-MLLM/Freeze-Omni) | Tencent + VITA team | 0.4k | Chunk-wise streaming speech encoder / **frozen LLM** (Qwen2-7B) / AR speech decoder + prefix tuning | Streaming, chunk 단위 state 예측으로 duplex 흉내 | 커스텀 (NOASSERTION) |
| [SpeechGPT](https://github.com/0nutation/SpeechGPT) | Fudan | 1.4k | HuBERT discrete unit / LLaMA-13B / unit vocoder — chain-of-modality (초기 세대, 비스트리밍) | 미지원 | Apache-2.0 |
| [Step-Audio2 (mini)](https://github.com/stepfun-ai/Step-Audio2) | StepFun | 1.5k | S3Tokenizer (CosyVoice 계열, 16kHz→50Hz 코드) / Qwen2 계열 8B / CosyVoice식 detokenizer, interleaved text-audio 출력 | Streaming, tool calling + RAG 지원 | Apache-2.0 |
| [Baichuan-Omni-1.5](https://github.com/baichuan-inc/Baichuan-Omni-1.5) | Baichuan | 0.2k | Baichuan-Audio-Tokenizer (12.5Hz, 8-codebook RVQ) / Baichuan LLM / flow-matching decoder | Streaming | Apache-2.0 (코드) + Model License |
| [Ultravox](https://github.com/fixie-ai/ultravox) | Fixie.ai | 4.5k | Whisper-large-v3-turbo encoder + multimodal projector / 임의 open LLM (Llama3, Mistral, Gemma, GLM) — **audio-in→text-out** (출력은 외부 TTS) | Streaming text 출력, 저지연 voice agent용 | MIT |
| [Sesame CSM-1B](https://github.com/SesameAILabs/csm) | Sesame AI Labs | 14.7k | Llama backbone + 소형 audio decoder → **Mimi RVQ code 생성** (contextual speech generation, S2S 대화모델의 TTS측 절반) | Streaming 생성 | Apache-2.0 |
| [Moonshine](https://github.com/moonshine-ai/moonshine) | Moonshine AI (구 Useful Sensors) | 10.8k | 경량 on-device streaming ASR (S2S 자체는 아니고 저지연 cascade stack의 STT 구성요소) | Streaming | 커스텀 |
| [Kimi-Audio](https://github.com/MoonshotAI/Kimi-Audio) | Moonshot AI | 4.7k | Whisper feature + discrete semantic token hybrid input / Qwen2.5-7B 기반 / chunk-wise streaming detokenizer (flow matching + BigVGAN) | Streaming | 코드 Apache-2.0 계열, weights 별도 |
| [VITA / VITA-1.5](https://github.com/VITA-MLLM/VITA) | VITA team (Tencent 등) | 2.5k | Omni-modal encoder / Mixtral·Qwen2 / TTS decoder, duplex를 위한 2-모델 스킴(v1) → E2E화(v1.5) | Streaming, non-awakening interaction + barge-in | 커스텀 |

주: Step-Audio(1세대) 저장소는 현재 API상 star 수가 비정상적으로 낮게 조회됨(저장소 재구성 추정) — 1세대는 130B 모델 [stepfun-ai/Step-Audio](https://github.com/stepfun-ai/Step-Audio), 현행 권장은 Step-Audio2. MiMo-Audio ([Xiaomi](https://huggingface.co/XiaomiMiMo), 7B, patch화된 RVQ token으로 few-shot audio LM)와 OpenS2S (arXiv 2507.05177, 완전 오픈 empathetic S2S)도 2025년 하반기 주목할 만한 신규 공개.

### 2.2 아키텍처 패턴 정리

E2E S2S 오픈소스는 크게 4가지 패턴으로 수렴:

1. **Full-duplex multistream (Moshi형)** — 사용자/모델 오디오를 병렬 스트림으로 상시 모델링. RQ-Transformer(Temporal + Depth)가 Mimi의 multi-codebook을 시간축과 codebook축으로 분해 예측하고, 모델 자신의 발화에 대한 text token("inner monologue")을 병행 예측해 품질을 끌어올림. 진정한 동시 청취/발화가 가능한 유일한 계열 (Moshi, 파생: 일본어 J-Moshi 등).
2. **Thinker–Talker 분리 (Qwen형)** — LLM(Thinker)은 text를 생성하고, 경량 Talker가 Thinker의 hidden state + text를 받아 speech token을 스트리밍 생성. 텍스트 지능 저하를 최소화하면서 저지연 음성 출력. Qwen2.5-Omni/Qwen3-Omni, MiniCPM-o(TDM 방식), LLaMA-Omni2가 이 계열.
3. **Interleaved / 병렬 token (GLM형)** — 단일 LLM이 text token과 audio token을 interleave하거나 병렬 head로 동시 생성. GLM-4-Voice(13:26 text:audio interleave), Step-Audio2, Baichuan-Audio, Mini-Omni(text-guided 병렬 생성).
4. **Frozen-LLM + 외곽 모듈 (Freeze-Omni형)** — LLM 파라미터를 동결하고 speech encoder/decoder + adapter만 학습해 "지능 보존 + 음성화". Freeze-Omni, Ultravox(입력측만), SALMONN-omni(codec injection 없이 continuous embedding).

Speech tokenizer는 **12.5Hz 저프레임률 single/multi-codebook**(Mimi, GLM-4-Voice tokenizer, Baichuan)과 **50Hz S3Tokenizer 계열**(CosyVoice, Step-Audio)로 양분되며, 디코더는 거의 전부 flow-matching(CosyVoice식) 또는 codec decoder(Mimi/SNAC/BigVGAN) 기반 streaming 합성으로 수렴.

---

## 3. 주요 논문 (2024–2026, arXiv ID)

### 3.1 Full-duplex 대화 모델링

| 논문 | arXiv | 요점 |
|---|---|---|
| Moshi: a speech-text foundation model for real-time dialogue | [2410.00037](https://arxiv.org/abs/2410.00037) | Mimi codec + RQ-Transformer + inner monologue, full-duplex, 이론 160ms |
| dGSLM: Generative Spoken Dialogue Language Modeling | [2203.16502](https://arxiv.org/abs/2203.16502) | Textless 2채널 dialogue LM, dual-tower + cross-attention (full-duplex의 원류) |
| SyncLLM: Beyond Turn-Based Interfaces | [2409.15594](https://arxiv.org/abs/2409.15594) | 시간 동기 chunk를 LLM에 주입해 duplex 실현 |
| OmniFlatten | [2410.17799](https://arxiv.org/abs/2410.17799) | speech/text token flatten + 점진적 학습으로 seamless 대화 |
| Freeze-Omni | [2411.00774](https://arxiv.org/abs/2411.00774) | frozen LLM 기반 저지연 S2S, chunk state 예측 duplex |
| VITA | [2408.05211](https://arxiv.org/abs/2408.05211) / VITA-1.5 [2501.01957](https://arxiv.org/abs/2501.01957) | omni-modal 상호작용, non-awakening + barge-in (v1은 2-모델 duplex 스킴) |
| SALMONN-omni | [2505.17060](https://arxiv.org/abs/2505.17060) | codec injection 없는 standalone full-duplex speech LLM, "thinking" 상태 토큰 |
| SALM-Duplex: Efficient and Direct Duplex Modeling | [2505.15670](https://arxiv.org/abs/2505.15670) | S2S LM의 효율적 direct duplex 모델링 |
| MinMo | [2501.06282](https://arxiv.org/abs/2501.06282) | Alibaba FunAudioLLM의 약 8B seamless voice interaction 모델, full-duplex 예측 모듈 |
| Towards a Japanese Full-duplex SDS (J-Moshi) | [2506.02979](https://arxiv.org/abs/2506.02979) | Moshi의 일본어 적응 사례 |

### 3.2 Speech tokenization / codec

| 논문 | arXiv | 요점 |
|---|---|---|
| SpeechTokenizer | [2308.16692](https://arxiv.org/abs/2308.16692) | RVQ 계층으로 semantic(1층, HuBERT distill)↔acoustic(잔여층) 분리 통합, SLMTokBench 제안 |
| Mimi codec | Moshi 논문([2410.00037](https://arxiv.org/abs/2410.00037)) 내 기술 | 24kHz→12.5Hz, 1.1kbps, 80ms latency streaming codec, semantic distill 포함 — 사실상 S2S 표준 codec |
| GLM-4-Voice tokenizer | [2412.02612](https://arxiv.org/abs/2412.02612) | Whisper encoder + VQ, 12.5Hz single-codebook supervised semantic token |
| Baichuan-Audio | [2502.17239](https://arxiv.org/abs/2502.17239) | 12.5Hz 8-codebook multi-codebook 이산화로 semantic+acoustic 보존 |

### 3.3 Interleaved audio-text 학습 / speech-text LM

| 논문 | arXiv | 요점 |
|---|---|---|
| SpiRit-LM (Meta) | [2402.05755](https://arxiv.org/abs/2402.05755) | speech-text interleaving으로 modality 전환 능력 학습 |
| GLM-4-Voice | [2412.02612](https://arxiv.org/abs/2412.02612) | text-to-token 모델로 합성한 interleaved speech-text 대규모 사전학습 |
| Interleaved Speech-Text LM for Streaming TTS | [2412.16102](https://arxiv.org/abs/2412.16102) | interleaving 기반의 단순 streaming TTS |
| Slamming: SLM on one GPU in a day | [2502.15814](https://arxiv.org/abs/2502.15814) | SLM 학습 레시피 경량화 |
| Qwen2.5-Omni | [2503.20215](https://arxiv.org/abs/2503.20215) | Thinker-Talker + TMRoPE (시간 정렬 멀티모달 RoPE) |
| Qwen3-Omni | [2509.17765](https://arxiv.org/abs/2509.17765) | MoE Thinker-Talker + AuT encoder, multi-codebook 저지연 |
| Kimi-Audio | [2504.18425](https://arxiv.org/abs/2504.18425) | hybrid(연속 feature + discrete token) 입력, chunk-wise streaming detokenizer |
| Step-Audio | [2502.11946](https://arxiv.org/abs/2502.11946) / Step-Audio 2 [2507.16632](https://arxiv.org/abs/2507.16632) | 130B unified 음성 모델 → 8B E2E, paralinguistic 이해 + retrieval 기반 tool 사용 |
| Step-Audio-AQAA | [2506.08967](https://arxiv.org/abs/2506.08967) | 완전 E2E expressive audio QA-Answer 모델 |
| LLaMA-Omni | [2409.06666](https://arxiv.org/abs/2409.06666) / LLaMA-Omni2 [2505.02625](https://arxiv.org/abs/2505.02625) | NAR unit decoder → AR streaming TTS로 진화 |
| Mini-Omni | [2408.16725](https://arxiv.org/abs/2408.16725) / Mini-Omni2 [2410.11190](https://arxiv.org/abs/2410.11190) | text-guided 병렬 audio 생성, 최초 오픈소스 E2E 계열 |
| SpeechGPT | [2305.11000](https://arxiv.org/abs/2305.11000) | discrete unit + chain-of-modality (선구적 연구) |
| Baichuan-Omni-1.5 | [2501.15368](https://arxiv.org/abs/2501.15368) | omni-modal + audio 생성, OpenAudioBench 공개 |
| Hibiki | 약 [2502.03382](https://arxiv.org/abs/2502.03382) | Moshi 구조 기반 동시통역 (streaming S2ST) |
| OpenS2S | [2507.05177](https://arxiv.org/abs/2507.05177) | 완전 오픈(데이터·코드·weights) empathetic S2S LLM |
| MiMo-Audio | [2512.23808](https://arxiv.org/abs/2512.23808) | audio LM의 few-shot learning 스케일링 (Xiaomi) |

---

## 4. S2S 벤치마크 / 평가

| 벤치마크 | arXiv / 링크 | 측정 대상 |
|---|---|---|
| **VoiceBench** | [2410.17196](https://arxiv.org/abs/2410.17196) | LLM 기반 voice assistant의 지식·instruction following·safety·robustness. AlpacaEval, SD-QA 등 텍스트 벤치를 음성화. 출력 평가는 주로 text 기준 |
| **AudioBench** | [2406.16020](https://arxiv.org/abs/2406.16020) | linguistic + paralinguistic 이해, audio scene 인식 (audio-LLM 범용 이해 평가) |
| **OpenAudioBench** | Baichuan-Omni-1.5 report ([2501.15368](https://arxiv.org/abs/2501.15368)) | audio 이해·추론 종합 (llama questions, TriviaQA, reasoning 등 음성판) |
| **URO-Bench** | [2502.17810](https://arxiv.org/abs/2502.17810) · [GitHub](https://github.com/Ruiqi-Yan/URO-Bench) | E2E 음성대화 모델의 Understanding / Reasoning / Oral conversation. basic 16 + pro 20 데이터셋, 다국어·multi-round·paralinguistics 포함. **S2S(음성 출력)까지 평가**하는 몇 안 되는 벤치 |
| **Full-Duplex-Bench** | [2503.04721](https://arxiv.org/abs/2503.04721) · [GitHub](https://github.com/DanielLin94144/Full-Duplex-Bench) | pause handling, backchannel, turn-taking, **user interruption(barge-in) 대응**을 자동 metric으로 평가. v1.5(overlap), v2(WebRTC 실시간 orchestrator + AI examiner), v3(2026-04, full-duplex voice agent의 tool use) |
| VocalBench | [2505.15727](https://arxiv.org/abs/2505.15727) | 음성 대화 능력(발성 품질 포함) 다면 평가 |
| WildSpeech-Bench | [2506.21875](https://arxiv.org/abs/2506.21875) | 실사용(wild) 시나리오의 E2E SpeechLLM 평가 |
| FLEXI | [2509.22243](https://arxiv.org/abs/2509.22243) | full-duplex human-LLM 상호작용 (긴급 개입 등 시나리오) |

평가 축은 (1) 텍스트 지능 보존도(VoiceBench류) → (2) 음성 출력 품질/paralinguistics(URO-Bench, VocalBench) → (3) 상호작용 역학: turn-taking·barge-in·backchannel(Full-Duplex-Bench, FLEXI)으로 진화 중. Serving playground라면 세 축을 모두 커버하는 것이 이상적이며, 특히 Full-Duplex-Bench v2의 WebRTC orchestrator 방식은 서빙 환경 자체를 평가 harness로 쓸 수 있어 참고 가치가 높음.

---

## 5. Serving Playground 관점 시사점

1. **Transport 표준**: 프론티어 3사 모두 "persistent bidirectional 연결 + JSON event 프로토콜"로 수렴 (OpenAI: WebRTC/WS/SIP, Google: WS Live API, AWS: HTTP/2 bidi stream). Playground의 공통 어댑터 계층도 event 스키마(session/audio/tool/turn 이벤트)로 추상화하는 것이 자연스러움.
2. **Latency 기준선**: Moshi 이론 160ms / 실측 약 200ms, GLM-4-Voice 10-token 선행 합성, Qwen3-Omni first-packet 이론 234ms, OpenAI 실서비스 약 600ms first-token. E2E 대화 latency 목표는 200–800ms 대역.
3. **Duplex 스펙트럼**: half-duplex(turn 기반, 대부분의 오픈 모델) → duplex 흉내(chunk state 예측: Freeze-Omni, MinMo) → true full-duplex(Moshi, GPT-Live). Playground는 barge-in 이벤트 처리 유무를 1급 기능으로 구분해야 함.
4. **오픈소스 우선순위 후보**: full-duplex 데모는 Moshi, 품질·기능 균형은 Qwen3-Omni / Step-Audio 2 mini(Apache-2.0, tool calling), 경량 실험은 Mini-Omni2 / LLaMA-Omni2, cascade 비교군은 Unmute(Kyutai STT+TTS) 또는 Ultravox + 외부 TTS.

---

### 주요 출처
- OpenAI: [Introducing gpt-realtime](https://openai.com/index/introducing-gpt-realtime/) · [Introducing GPT-Live](https://openai.com/index/introducing-gpt-live/) · [Realtime latency at scale](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/) · [Realtime API docs](https://developers.openai.com/api/docs/guides/realtime)
- Google: [Gemini Live API overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api) · [Gemini 3.1 Flash Live](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-flash-live/)
- AWS: [Nova Sonic 발표](https://aws.amazon.com/about-aws/whats-new/2025/04/amazon-nova-sonic-speech-to-speech-conversations-bedrock/) · [Nova 2 Sonic](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-nova-2-sonic-real-time-conversational-ai) · [Bidirectional Streaming API](https://docs.aws.amazon.com/nova/latest/userguide/speech-bidirection.html)
- 오픈소스: [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) · [zai-org/GLM-4-Voice](https://github.com/zai-org/GLM-4-Voice) · [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) · [stepfun-ai/Step-Audio2](https://github.com/stepfun-ai/Step-Audio2) · [fixie-ai/ultravox](https://github.com/fixie-ai/ultravox) · [SesameAILabs/csm](https://github.com/SesameAILabs/csm) · [DanielLin94144/Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)
