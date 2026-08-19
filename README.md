# nobody-stream

**Server / Production Speech-to-Speech (S2S) serving playground.**

같은 realtime voice-agent 아키텍처를 Edge([nobody-flux](https://github.com/ummjevel/nobody-flux))와
Server(이 레포)에서 각각 어떻게 설계해야 하는지 비교하는 것이 장기 목표다.
두 레포는 동일한 스트리밍 인터페이스(`ASR / LLM / TTS / VoicePipeline`)와 벤치마크 철학을 공유한다.

| | nobody-flux (Edge) | nobody-stream (Server) |
|---|---|---|
| 실행 환경 | CPU / edge GPU | Server GPU |
| 최적화 초점 | 모델 크기, quantization, ONNX, 로컬 latency, low-memory | GPU serving, batching, concurrency, TTFT/TTFA, KV cache, autoscaling |
| 파이프라인 | On-device cascade S2S | Cascade S2S + E2E S2S (둘 다 지원) |

## 두 가지 파이프라인 트랙

1. **Cascade S2S** — `VAD → ASR → LLM → TTS`, 각 컴포넌트를 독립적으로 스트리밍 연결
2. **E2E S2S** — audio-in → audio-out 단일 모델 (예: Moshi, GPT-4o Realtime 계열).
   동일한 `VoicePipeline` 인터페이스 뒤에 숨겨서 같은 벤치마크를 돌린다.

## 공유 인터페이스

```python
class ASR:
    async def stream(audio): ...

class LLM:
    async def stream(messages): ...

class TTS:
    async def stream(text): ...

class VoicePipeline:
    async def run(audio): ...
```

실제 정의는 [`src/nobody_stream/core/interfaces.py`](src/nobody_stream/core/interfaces.py) 참고.

## Metrics

- VAD → ASR partial latency
- ASR final latency
- LLM TTFT (time to first token)
- TTS TTFA (time to first audio)
- End-to-end response latency (user speech end → agent audio start)
- RTF (real-time factor)
- GPU / CPU utilization, memory
- Concurrent sessions

## Roadmap

- **Phase 1 — Streaming cascade** ✅: faster-whisper → vLLM(Qwen3-8B) → CosyVoice 3
- **Phase 2 — Conversational** ✅: VAD, barge-in, cancel/truncate, audio queue,
  session state, WebSocket 엔드포인트 (E2E 어댑터 실서버 검증만 남음)
- **Phase 3 — Scale** (진행 중): 동시 세션 하네스·p50/p95·리소스 트래킹 완료,
  1/10/50 실측은 H100에서

로컬 4세션 실측에서 **TTS가 유일한 동시성 병목**으로 확인됐다 (LLM TTFT는 세션
수와 무관하게 0.04초로 평평). 자세한 수치는 [`docs/roadmap.md`](docs/roadmap.md).

두 트랙 모두 같은 벤치마크로 돌린다:

```bash
python benchmarks/run_turn_bench.py --config configs/cascade.yaml --input fixtures/hello_ko.wav
python benchmarks/run_turn_bench.py --config configs/e2e.yaml     --input fixtures/hello_ko.wav
```

자세한 내용은 [`docs/roadmap.md`](docs/roadmap.md).

## Repository layout

```
nobody-stream/
├── docs/
│   ├── research/          # S2S / cascade S2S 리서치 노트
│   ├── architecture.md
│   └── roadmap.md
├── src/nobody_stream/
│   ├── core/              # 공유 인터페이스, 타입, 이벤트
│   ├── vad/               # VAD 구현 (Silero, ...)
│   ├── asr/               # streaming ASR 구현 (faster-whisper, ...)
│   ├── llm/               # LLM 클라이언트 (vLLM OpenAI-compatible, ...)
│   ├── tts/               # streaming TTS 구현
│   ├── s2s/               # E2E S2S 모델 어댑터 (Moshi, realtime API, ...)
│   ├── pipeline/          # cascade / e2e VoicePipeline 조립
│   ├── serving/           # WebSocket 서버, 세션 관리
│   └── metrics/           # latency/RTF/utilization 측정
├── benchmarks/            # 파이프라인 벤치마크 스크립트
├── configs/               # 파이프라인 구성 yaml
├── scripts/slurm/         # sbatch 스크립트 (Qwen3-Omni 서빙 / 스모크 테스트)
├── examples/
└── tests/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# 컴포넌트별 extra: pip install -e ".[asr,tts,serving]"
```
