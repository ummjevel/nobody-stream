# Conversational Speech Models 리서치: Sesame CSM과 LLM-backbone 대화형 TTS 생태계

> 조사일: 2026-08-14. Speech-to-Speech serving playground를 위한 기술 리서치.
> 대상: 대화 히스토리(text + audio)를 조건으로 받아 문맥에 맞는 prosody를 생성하는 "contextual / conversational speech generation" 모델군.

---

## 1. Sesame CSM (Conversational Speech Model) 심층 분석

### 1.1 개요

- **GitHub**: https://github.com/SesameAILabs/csm (약 14.7k stars, Apache-2.0)
- **Weights**: https://huggingface.co/sesame/csm-1b (Apache-2.0, 2025-03-13 공개)
- **기술 문서**: 논문 없음. 블로그 포스트 ["Crossing the uncanny valley of conversational voice"](https://www.sesame.com/blog/crossing-the-uncanny-valley-of-voice) (2025-02)가 유일한 1차 자료. arXiv paper가 없다는 점에 유의.

CSM은 text와 audio 입력으로부터 **Mimi RVQ audio code를 생성하는** speech generation 모델이다. Sesame는 이를 "Voice Presence" — 대화 문맥에 맞는 감정, 톤, 페이싱을 갖춘 음성 — 달성을 위한 접근으로 포지셔닝한다.

### 1.2 아키텍처

**두 개의 autoregressive transformer (둘 다 Llama 아키텍처 변형):**

1. **Backbone** (multimodal): text token(Llama tokenizer)과 audio token을 interleave하여 입력받고, **zeroth codebook**(semantic)을 예측
2. **Audio Decoder** (경량): backbone의 hidden state와 codebook 0에 조건화되어 나머지 **codebook 1..N-1**(acoustic)을 프레임 내에서 순차 샘플링

**Audio tokenizer**: Kyutai의 **Mimi** (split-RVQ codec) — 프레임당 semantic codebook 1개 + acoustic codebook N-1개, **12.5 Hz**, 약 1.1kbps. 생성된 frame은 다시 backbone에 autoregressive하게 피드백되어 audio EOT까지 반복.

**모델 사이즈 3종** (블로그 기준):

| 변형 | Backbone | Decoder | 공개 여부 |
|---|---|---|---|
| Tiny | 1B | 100M | **공개 (CSM-1B)** |
| Small | 3B | 250M | 미공개 |
| Medium | 8B | 300M | 미공개 (Maya/Miles 데모 추정 기반) |

- 학습 데이터: 약 100만 시간(주로 영어), 5 epochs, sequence length 2048 tokens (오디오 약 2분 분량의 대화 컨텍스트)
- **Maya 데모와 오픈 가중치의 격차**: 화제가 된 Maya/Miles 데모는 더 큰 모델(Medium 계열) + 별도 LLM + full-duplex 파이프라인 조합이며, 공개된 것은 Tiny(1B) 가중치뿐이다.

### 1.3 Compute Amortization Trick

RVQ 계층 전체를 매 프레임 학습하면 메모리 부담이 커서, **audio decoder는 프레임의 랜덤 1/16 subset에서만 학습하고 zeroth codebook은 모든 프레임에서 학습**한다. 체감 품질 저하 없이 학습 메모리를 크게 절감 — RVQ 기반 speech LM 학습의 대표적인 트릭으로 이후 여러 모델이 참조.

### 1.4 Context Conditioning

CSM의 핵심 차별점. `Segment(speaker, text, audio)` 리스트로 **이전 대화 턴의 화자 ID + transcript + 오디오**를 프롬프트로 제공하면, 이어지는 발화의 prosody/톤이 문맥에 맞게 생성된다. 블로그의 CMOS 평가에서: 컨텍스트 없이는 인간 녹음과 무승부(구별 불가 수준), **대화 컨텍스트를 주면 여전히 인간 녹음이 선호됨** — 즉 "문맥 적합 prosody"가 미해결 과제임을 스스로 보여준 것이 "uncanny valley" 논지의 핵심.

### 1.5 한계와 실시간성

- **텍스트 생성 불가**: CSM은 audio generation 전용 모델로, 대화 내용 생성은 **외부 LLM이 필수** (README 명시). 즉 S2S 캐스케이드의 "TTS half"다.
- **공식 streaming 미지원**: 공식 repo는 전체 생성 후 반환. 요구 사항은 CUDA GPU (CUDA 12.4/12.6 테스트), Python 3.10, Llama-3.2-1B 접근 권한.
- **Transformers 네이티브 지원**: `transformers >= 4.52.1`에 CSM 통합됨.
- **커뮤니티 포크로 실시간 달성 가능**:
  - [davidbrowne17/csm-streaming](https://github.com/davidbrowne17/csm-streaming) (약 460 stars): chunk 단위 streaming, frame batching, bf16, Flash Attention, finetuning 코드 포함. **RTX 4090에서 RTF 약 0.28** (10초 오디오를 2.8초에 생성) — 실시간의 약 3.5배 속도. realtime 데모는 vLLM 기반.
  - [senstella/csm-mlx](https://github.com/senstella/csm-mlx) (약 410 stars): Apple Silicon MLX 포트.

### 1.6 Sesame의 이후 행보 (2025–2026)

- **2025-03**: CSM-1B 공개 이후 추가 오픈 모델 릴리스 없음 (3B/8B 미공개 유지).
- **2025-11~12**: 약 $250M Series B (a16z, Spark Capital 등).
- **2026-05-28**: iOS 앱 공개 프리뷰 출시 — Maya, Miles, Simone, Charlie 4개 에이전트, persistent memory 탑재.
- 장기적으로 2027년 스마트 글래스 탑재 목표. 오픈소스 관점에서는 CSM-1B가 사실상 마지막 공개물.

---

## 2. 유사 모델: LLM-backbone / Conversational Speech Generation 계열

### 2.1 비교 테이블

Stars는 2026-08 기준 GitHub API 실측값(반올림). "Context-cond."는 대화 히스토리(이전 턴 text+audio) 조건화 여부.

| Model | Org | Stars | Backbone / Codec | Context-cond. | Streaming | License (code / weights) |
|---|---|---|---|---|---|---|
| [CSM-1B](https://github.com/SesameAILabs/csm) | Sesame AI | 약 14.7k | Llama 1B + 100M decoder / Mimi 12.5Hz | **예** (턴별 text+audio Segment) | 공식 미지원 (커뮤니티 포크로 가능) | Apache-2.0 |
| [Orpheus TTS](https://github.com/canopyai/Orpheus-TTS) | Canopy Labs | 약 6.3k | Llama-3.2-3B / SNAC | 제한적 (prompt 내 text-audio 쌍, 대화 구조는 아님) | **예** (vLLM, TTFA 약 200ms, input streaming 시 약 100ms) | Apache-2.0 |
| [Dia](https://github.com/nari-labs/dia) | Nari Labs | 약 19.4k | 1.6B 단일 transformer / DAC | 부분적 (audio prompt + `[S1]/[S2]` 대본 전체를 one-pass 생성, non-verbal 포함) | 아니오 | Apache-2.0 |
| [Dia2](https://github.com/nari-labs/dia2) | Nari Labs | 약 1.2k | 1B / 2B / Mimi | **예** (화자별 prefix audio로 대화 문맥 조건화) | **예** (text·audio 모두 streaming, 최대 약 2분) | Apache-2.0 |
| [Llasa](https://github.com/zhenye234/LLaSA_training) | HKUST Audio | 약 660 | Llama 1B/3B/8B / XCodec2 (single-VQ 65,536 tokens) | 아니오 (speech prompt 이어쓰기만) | 아니오 | weights CC-BY-NC-4.0 |
| [OuteTTS](https://github.com/edwko/OuteTTS) | OuteAI | 약 1.4k | Llama-3.2-1B 등 / (WavTokenizer→DAC) | 아니오 (JSON speaker profile) | 부분적 (llama.cpp/vLLM/EXL2 백엔드) | Apache-2.0 (일부 weights CC-BY-NC 계열) |
| [Higgs Audio v2](https://github.com/boson-ai/higgs-audio) | Boson AI | 약 8.3k | Llama-3.2-3B + DualFFN (3.6B+2.2B) / 자체 25fps unified tokenizer | **예** (ChatML식 멀티턴 + reference audio, multi-speaker dialogue) | 부분적 (vLLM 호환 engine 제공) | 코드 Apache-2.0 / weights 커스텀 라이선스 |
| [Parler-TTS](https://github.com/huggingface/parler-tts) | Hugging Face | 약 5.6k | 약 880M decoder + T5 text encoder / DAC | 아니오 (자연어 description으로 스타일 제어) | 부분적 (chunk streaming 예제) | Apache-2.0 (2024 이후 사실상 유지보수 중단) |
| [MegaTTS 3](https://github.com/bytedance/MegaTTS3) | ByteDance | 약 6.1k | 0.45B latent diffusion transformer (**LLM backbone 아님**) | 아니오 | 아니오 | Apache-2.0 |
| [Muyan-TTS](https://github.com/MYZY-AI/Muyan-TTS) | MYZY AI | 약 480 | Llama-3.2-3B (podcast 특화) | 아니오 | 아니오 | Apache-2.0 |
| [Vui](https://github.com/fluxions-ai/vui) | Fluxions AI | 약 740 | 100M~300M Llama-style 소형 speech transformer | 부분적 (Vui.ABRAHAM: 대화 인지형, non-verbal 학습) | **예** (repo가 WebRTC 실시간 어시스턴트로 확장, 4090에서 약 9x realtime) | Apache-2.0 |
| [Kyutai TTS](https://github.com/kyutai-labs/delayed-streams-modeling) | Kyutai | 약 3.0k | 1.6B Delayed Streams transformer / Mimi | 아니오 (voice embedding 조건화) | **예** (최초의 text-input streaming TTS, TTFA 약 220ms) | 코드 Apache-2.0 / weights CC-BY-4.0 |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | Resemble AI | 약 26k | 0.5B Llama backbone | 아니오 (emotion exaggeration 제어) | **예** | MIT (PerTh watermark 기본 내장) |
| [VibeVoice](https://github.com/microsoft/VibeVoice) | Microsoft | 약 52.7k | Qwen2.5 1.5B/7B + next-token diffusion / 7.5Hz tokenizer | 부분적 (최대 4화자·90분 대본을 문맥 일관되게 생성) | Realtime-0.5B 변형 (약 300ms, text streaming) | MIT ([커뮤니티 포크](https://github.com/vibevoice-community/VibeVoice) 약 1.5k stars가 코드 보존) |
| [IndexTTS2](https://github.com/index-tts/index-tts) | Bilibili | 약 22.9k | GPT-style AR + duration control | 아니오 (emotion-timbre 분리 제어) | 부분적 | 코드 Apache-2.0 / weights 별도 조건 |
| [SoulX-Podcast](https://github.com/Soul-AILab/SoulX-Podcast) | Soul AI Lab | 약 3.5k | Qwen3-1.7B 기반 dialogue LM | **예** (멀티턴·멀티스피커 팟캐스트, 90분+ 화자 일관성) | 부분적 | Apache-2.0 |
| [NeuTTS Air](https://github.com/neuphonic/neutts) | Neuphonic | 약 6.2k | 0.5B Qwen backbone (GGML, on-device) | 아니오 | 부분적 | Apache-2.0 |
| Maya1 ([HF](https://huggingface.co/maya-research/maya1)) | Maya Research | HF 중심 | 3B Llama-style / SNAC, 자연어 voice design | 아니오 | **예** (vLLM streaming) | Apache-2.0 |

### 2.2 모델별 노트

- **Orpheus TTS** (2025-03): "LLM이 그대로 TTS가 된다"는 흐름을 대중화한 모델. 약 10만 시간 영어 학습, 감정 태그(`<laugh>`, `<sigh>` 등) 제어, vLLM으로 서빙하는 것이 기본 경로. 2025-04 다국어 research preview 공개. 논문 없음(블로그).
- **Dia → Dia2**: Dia(2025-04)는 대본 전체를 한 번에 dialogue로 렌더링하는 방식으로 스타 급등(약 19.4k). **Dia2(2025-11)는 이 계열에서 CSM과 가장 유사한 포지션** — Mimi codec, 화자별 prefix audio 조건화, 첫 몇 단어만 입력돼도 생성 시작하는 실시간 스트리밍. CUDA graph 최적화 포함.
- **Llasa**: "표준 Llama + single-layer VQ codec"이라는 가장 순수한 정렬. train-time/inference-time compute scaling 연구가 본론(arXiv 2502.04128). 25만 시간 중-영 데이터. 가중치가 CC-BY-NC라 상용 불가.
- **Higgs Audio v2** (2025-07): 1,000만+ 시간(AudioVerse) 학습, DualFFN adapter로 Llama FLOPs를 유지하며 audio token 처리. EmergentTTS-Eval에서 gpt-4o-mini-tts 대비 Emotions 75.7% 승률. **v3(2026-06, 4B, 102개 언어)는 non-commercial 라이선스로 전환**되고 SGLang-Omni로 실시간 서빙되는 점 주의.
- **Parler-TTS**: 이 계열의 초기 레퍼런스 구현(데이터·전처리·학습 코드 전부 공개)이지만 conversational context 개념은 없고 프로젝트가 사실상 동결 상태.
- **MegaTTS 3**: LLM backbone이 아닌 latent diffusion transformer(sparse alignment) — 비교군으로서 "non-LLM 고품질 zero-shot TTS"의 대표.
- **Kyutai TTS** (2025-07): Delayed Streams Modeling(arXiv 2509.08753)으로 **텍스트조차 스트리밍으로 입력받는** 유일 계열. LLM 토큰 출력을 그대로 파이프 가능 — S2S 캐스케이드 지연 최소화에 가장 직접적. Rust production 서버 제공.
- **Chatterbox**: 스타 수 기준 이 계열 최대(약 26k). 2026년 Multilingual v3로 21+개 언어, 모든 출력에 PerTh watermark. [chatterbox-vllm](https://github.com/randombk/chatterbox-vllm) 커뮤니티 포트 존재.
- **VibeVoice**: 멀티스피커 장문 대화 생성의 스타 리더(약 52.7k). 공식 repo가 2025년 말 한 차례 정리되어 커뮤니티 포크가 학습 코드를 보존 중. Realtime-0.5B 변형이 약 300ms로 스트리밍.

---

## 3. S2S 관점에서의 포지셔닝

### 3.1 세 가지 레이어

```
[플레인 TTS]            Kokoro, MegaTTS3, Parler-TTS
  문장 단위, 문맥 무시     → 빠르고 저렴하나 턴 간 prosody 단절

[Conversational TTS]    CSM, Dia2, Higgs Audio, SoulX-Podcast, (Orpheus/Vui 부분적)
  ASR → LLM → 이 모델     → "캐스케이드의 TTS half". 대화 히스토리(text+audio)를
  (본 리서치의 대상)         조건으로 받아 문맥 적합 prosody 생성. 텍스트 생성은 못 함.

[E2E S2S]               Moshi (Kyutai, arXiv 2410.00037), Qwen 계열 omni 모델
  audio-in → audio-out    → full-duplex, 최저 지연. 대신 LLM 교체·프롬프트 제어가 어려움
```

핵심 구분: **CSM류는 Moshi와 달리 대화 내용을 스스로 생성하지 못한다.** 반면 Moshi 같은 E2E 모델 대비 "LLM을 자유롭게 갈아끼울 수 있다"는 것이 캐스케이드의 장점이고, CSM류는 그 캐스케이드에서 플레인 TTS가 잃는 대화 문맥 prosody를 복원하는 위치다. 흥미롭게도 CSM과 Dia2가 모두 Moshi의 **Mimi codec**을 차용 — 12.5Hz 저프레임레이트 RVQ가 이 계열의 사실상 표준 인터페이스가 됐다.

### 3.2 Serving 관점 정리

- **vLLM-servable 여부**: backbone이 표준 Llama/Qwen이면 vLLM/SGLang에 태우기 쉽다 — Orpheus(공식 경로), Llasa, OuteTTS, Maya1, Chatterbox(커뮤니티 포트), Higgs Audio(vLLM engine 동봉, v3는 SGLang-Omni). **CSM은 backbone+decoder 2단 구조라 vLLM에 그대로 올리기 어렵고**, 커뮤니티(csm-streaming)가 backbone만 vLLM화하는 식으로 우회.
- **KV cache 재사용**: conversational TTS의 서빙상 최대 이점이자 비용. 대화 히스토리(text+audio token)가 프롬프트로 계속 재등장하므로 **prefix caching으로 턴마다 재계산을 피하는 것**이 핵심 최적화. CSM 기준 컨텍스트 상한이 2048 token(약 2분)이라 캐시 크기는 관리 가능한 수준.
- **공개된 지연 수치** (참고용, 하드웨어·조건 상이):
  - Orpheus: streaming TTFA 약 200ms (input streaming 시 약 100ms)
  - Kyutai TTS: 약 220ms, text-input streaming
  - VibeVoice-Realtime-0.5B: 약 300ms
  - CSM-1B (커뮤니티): RTX 4090 RTF 약 0.28, chunk streaming으로 체감 TTFA 수백 ms
  - Chatterbox / Dia2: 실시간 스트리밍 지원 명시, 공식 TTFA 수치는 미공표
- **서빙 시스템 연구**: VoxServe (arXiv 2602.00269) — speech LM 전용 streaming-centric serving 시스템으로 H100 1장에서 Orpheus-3B 등의 TTFA/streaming viability를 벤치마크. 이 playground의 직접적인 선행 연구로 참고 가치 높음.

---

## 4. 주요 논문 / 1차 자료

| 자료 | ID / 링크 | 비고 |
|---|---|---|
| Sesame CSM | 논문 없음 — [블로그](https://www.sesame.com/blog/crossing-the-uncanny-valley-of-voice) | "Crossing the uncanny valley of conversational voice", 2025-02 |
| Llasa | [arXiv 2502.04128](https://arxiv.org/abs/2502.04128) | Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis |
| Parler-TTS (원논문) | [arXiv 2402.01912](https://arxiv.org/abs/2402.01912) | Lyth & King, Natural language guidance of high-fidelity TTS |
| MegaTTS 3 | [arXiv 2502.18924](https://arxiv.org/abs/2502.18924) | Sparse Alignment Enhanced Latent Diffusion Transformer |
| Muyan-TTS | [arXiv 2504.19146](https://arxiv.org/abs/2504.19146) | $50K 예산 podcast TTS |
| Kyutai DSM | [arXiv 2509.08753](https://arxiv.org/abs/2509.08753) | Delayed Streams Modeling (Kyutai TTS/STT 기반) |
| Moshi (Mimi codec 포함) | [arXiv 2410.00037](https://arxiv.org/abs/2410.00037) | E2E full-duplex S2S, Mimi codec 정의 |
| VibeVoice | [arXiv 2508.19205](https://arxiv.org/abs/2508.19205) | Next-token diffusion, 멀티스피커 장문 |
| IndexTTS2 | [arXiv 2506.21619](https://arxiv.org/abs/2506.21619) | Duration control + emotion-timbre 분리 |
| SoulX-Podcast | [arXiv 2510.23541](https://arxiv.org/abs/2510.23541) | 멀티턴·방언·paralinguistic 팟캐스트 |
| VoxServe | [arXiv 2602.00269](https://arxiv.org/abs/2602.00269) | Speech LM streaming serving 시스템 |
| Orpheus / Dia / Chatterbox / Higgs | 논문 없음 (블로그·README) | Orpheus·Dia는 기술 블로그, Higgs는 자체 기술 문서 |

---

## 5. Serving Playground 시사점

1. **CSM-1B는 "conversational context conditioning" 데모의 표준 재료**지만, 공식 코드는 non-streaming이므로 playground에서는 csm-streaming 계열 구현 또는 `transformers 4.52+` 통합을 기반으로 chunk streaming을 직접 구성해야 한다. 2단(backbone+decoder) 구조라 vLLM 단일 서빙은 불가 — backbone만 continuous batching에 태우고 decoder는 per-frame 루프로 두는 하이브리드가 현실적.
2. **vLLM 친화도 기준으로 계열이 갈린다**: Orpheus/Llasa/Maya1처럼 "표준 LLM + flat codec token" 구조는 기존 LLM serving 스택을 그대로 재사용(TTFA 약 100–200ms 달성 사례). CSM/Dia2처럼 RVQ 계층 분리 구조는 품질·컨텍스트 면에서 유리하지만 커스텀 서빙 코드가 필요. playground에서 두 구조를 나란히 벤치마크하면 좋은 비교축이 된다.
3. **대화 컨텍스트 = prefix cache 문제**: 턴마다 누적되는 컨텍스트 오디오 token의 KV cache 재사용(automatic prefix caching)이 conversational TTS 서빙의 성능 분기점. CSM은 2048 token(약 2분) 상한이 있어 sliding window 정책 설계가 필요하다.
4. **2026년 시점의 실용 추천**: 실시간 S2S 캐스케이드 데모에는 **Kyutai TTS(텍스트 스트리밍 입력)** 또는 **Dia2(대화 prefix + 스트리밍)**가 CSM보다 통합이 쉽고, 품질·표현력 상한 데모에는 **Higgs Audio v2**(단, weights 라이선스 확인 필수), 가장 낮은 진입장벽·상용 안전성은 **Chatterbox(MIT)**. CSM은 "context conditioning의 원형"으로서 교육·비교 가치가 크다.
5. **라이선스 주의점**: Llasa weights(CC-BY-NC), Higgs v2/v3 weights(커스텀·NC), IndexTTS2 weights(별도 조건)는 상용 배포 불가 또는 제한. Apache-2.0/MIT로 코드·가중치 모두 자유로운 것은 CSM-1B, Orpheus, Dia/Dia2, Chatterbox, Kyutai TTS(CC-BY-4.0), SoulX-Podcast, Maya1 정도다.
6. **모두 외부 LLM이 필요하다**: 이 계열 전체가 텍스트 생성 능력이 없으므로, playground의 캐스케이드 구성은 `ASR → LLM(스트리밍 토큰 출력) → conversational TTS`가 기본형이고, LLM 토큰 스트림을 TTS 입력 스트림으로 잇는 구간(문장 경계 vs 토큰 단위)이 TTFA를 좌우한다.

---

Sources: [SesameAILabs/csm](https://github.com/SesameAILabs/csm), [Sesame blog](https://www.sesame.com/blog/crossing-the-uncanny-valley-of-voice), [sesame/csm-1b](https://huggingface.co/sesame/csm-1b), [csm-streaming](https://github.com/davidbrowne17/csm-streaming), [csm-mlx](https://github.com/senstella/csm-mlx), [TechCrunch (Sesame iOS)](https://techcrunch.com/2026/05/28/sesame-the-conversational-ai-startup-from-oculus-founders-launches-its-ios-app/), [Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS), [nari-labs/dia](https://github.com/nari-labs/dia), [nari-labs/dia2](https://github.com/nari-labs/dia2), [Llasa arXiv](https://arxiv.org/abs/2502.04128), [OuteTTS](https://github.com/edwko/outetts), [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio), [Higgs v2 HF](https://huggingface.co/bosonai/higgs-audio-v2-generation-3B-base), [SGLang Higgs v3](https://www.lmsys.org/blog/2026-06-04-higgs-audio-v3-tts/), [parler-tts](https://github.com/huggingface/parler-tts), [Parler arXiv](https://arxiv.org/abs/2402.01912), [MegaTTS3](https://github.com/bytedance/MegaTTS3), [Muyan-TTS arXiv](https://arxiv.org/abs/2504.19146), [fluxions-ai/vui](https://github.com/fluxions-ai/vui), [delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling/), [Kyutai TTS](https://kyutai.org/tts/), [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox), [Chatterbox v3](https://www.resemble.ai/resources/chatterbox-multilingual-v3-tts-with-embedded-watermarking-for-25-languages), [VibeVoice](https://microsoft.github.io/VibeVoice/), [VibeVoice arXiv](https://arxiv.org/abs/2508.19205), [IndexTTS2 arXiv](https://arxiv.org/abs/2506.21619), [SoulX-Podcast arXiv](https://arxiv.org/abs/2510.23541), [DSM arXiv](https://arxiv.org/html/2509.08753v1), [VoxServe arXiv](https://arxiv.org/pdf/2602.00269)
