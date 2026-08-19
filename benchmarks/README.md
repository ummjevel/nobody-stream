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

## 스크립트

- `run_turn_bench.py` — cascade 단일 턴 latency 측정. 16kHz mono WAV 입력 →
  합성 오디오 + `TurnMetrics.summary()` JSON 출력.

  ```bash
  export VLLM_BASE_URL=http://localhost:8000/v1
  export COSYVOICE_MODEL_DIR=... COSYVOICE_PROMPT_WAV=... COSYVOICE_PROMPT_TEXT=...
  python benchmarks/run_turn_bench.py --input fixtures/hello_ko.wav
  ```

- `e2e_smoke.py` — Qwen3-Omni(vLLM-Omni) 한국어 E2E 스모크 테스트.
  텍스트/오디오 입력 → 텍스트+오디오 출력, TTFT/TTFA/RTF 측정.
  서버에서 sbatch로 한 번에 돌리려면 `scripts/slurm/qwen3_omni_smoke.sbatch`
  (자세한 사용법은 `scripts/slurm/README.md`).

- `run_concurrency_bench.py` — 동시 세션 부하 테스트. WebSocket 서버를 먼저 띄운 뒤:

  ```bash
  python -m nobody_stream.serving.app --config configs/cascade.yaml   # 터미널 1
  python benchmarks/run_concurrency_bench.py --sessions 1 10 50 \
      --input fixtures/vad_ko.wav --url ws://localhost:8080/ws        # 터미널 2
  ```

  세션 수별로 latency 분포(p50/p95)와 GPU/CPU 사용률을 같은 구간에서 기록해
  `results/concurrency.json`에 저장한다. 입력은 무음이 앞뒤로 붙은 fixture여야
  VAD가 발화 경계를 잡는다(`fixtures/vad_ko.wav`).

- `ws_client.py` — 위 두 스크립트가 공유하는 WebSocket 세션 클라이언트.

## 지표가 비어 있을 때

`e2e_response`와 `asr_final`은 발화 종료 시각(`speech_end`)이 있어야 계산된다.
WebSocket 세션에서는 VAD 이벤트로 자동 기록되고, `run_turn_bench.py`에서는
입력 스트림의 끝을 speech_end로 본다. VAD 없이 파이프라인을 직접 호출하면
이 두 지표는 빠진다.
