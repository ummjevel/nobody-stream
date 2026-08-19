# 실험 헌장 (Experiment Charter)

이 문서는 **실험을 돌리기 전에** 채택 기준을 못 박기 위한 것이다.
수치를 본 뒤에 기준을 옮기면 "효과가 있다"는 결론이 항상 나오기 때문에,
임계값은 여기 커밋된 값이 유일한 근거이고 사후 수정하지 않는다.
탈락한 후보도 지우지 않고 결과와 이유를 남긴다 — 안 되는 것을 아는 것도 측정 결과다.

## 공통 측정 규약

모든 후보는 아래 조건을 동일하게 지킨다. 하나라도 다르면 그 수치는 비교에 쓰지 않는다.

- **동일 fixture**: `fixtures/` 의 한국어 발화 세트. 재생성은 `scripts/local/make_fixtures_wsl.sh`.
- **동일 하네스**: `benchmarks/run_concurrency_bench.py --sessions 1,2,4 --warmup`
- **워밍업 1회 제외**: 첫 세션 콜드 스타트가 `asr_final` 을 12.6s 로 튀게 만든 전례가 있다.
- **GPU 단독**: RTX 5090 한 장에 다른 실험이 동시에 올라가지 않는다. 워크트리는 코드 격리용이고
  측정은 항상 직렬이다. 동시에 재면 서로 GPU 를 뺏어 latency 가 오염되는데, 그게 정확히
  우리가 재려는 값이다.
- **재기동 후 측정**: 구성 변경 시 vLLM 과 WS 서버를 내렸다 올린 뒤 측정한다.
- **3회 반복**: 구성당 3회 돌려 p50 을 취한다. 회차 간 편차가 20% 를 넘으면 원인을 찾기 전까지
  판정하지 않는다.

## 기준선 (baseline)

RTX 5090 1장, warmup 제외 p50(초). vLLM Qwen3-8B + faster-whisper large-v3-turbo(GPU, num_workers=4)
+ CosyVoice3 (fp16, 가속 옵션 없음).

| 동시 세션 | asr_final | llm_ttft | tts_ttfa | e2e_response |
|---|---|---|---|---|
| 1 | 0.26 | 0.04 | 4.85 | 5.15 |
| 2 | 0.60 | 0.04 | 10.40 | 11.05 |
| 4 | 0.89 | 0.05 | 21.14 | 22.09 |

4세션 p95 `e2e_response` 는 51s 로 tail 이 무너진다.
`llm_ttft` 는 세션 수와 무관하게 평평했다 — vLLM 의 continuous batching 이 제 역할을 하고 있어
**LLM 단 최적화는 실험 대상에서 제외**한다.

## 후보와 채택 임계값

### A. CosyVoice3 `load_vllm` / `load_trt` / `trt_concurrent`

측정된 유일한 동시성 병목(TTS)에 직접 대응한다. 모델을 바꾸는 게 아니라 우리가 켜지 않은
스위치를 켜는 것이라, 실패해도 원인이 명확하다. vLLM 단독과 vLLM+TRT 를 별도 구성으로 잰다.

- **주 지표**: 4세션 p50 `tts_ttfa`
- **채택**: `tts_ttfa` ≤ **14.80s** (기준선 21.14s 대비 30% 이상 개선)
- **동시 조건**: 1세션 p50 `tts_ttfa` ≤ **5.34s** (기준선 4.85s 대비 10% 초과 악화 금지).
  동시성을 얻으려고 단일 응답성을 팔면 실시간 대화에서는 손해다.
- **품질 게이트**: 합성 오디오를 fixture 전 문장에 대해 재전사했을 때 CER 이 기준선 대비
  +2%p 이내. 잘림/무음 구간이 없을 것.
- **탈락 시**: TRT 엔진 빌드가 sm_120(Blackwell)에서 실패하면 그 사실 자체를 기록하고
  vLLM 단독 결과만으로 판정한다.

### B. Nemotron 3.5 ASR streaming 0.6B

현재 ASR 은 누적 버퍼를 1초마다 재전사하는 O(n²) 구조다. 진짜 스트리밍 모델로 바꾸면
구조 자체가 사라진다. 한국어 공식 지원(FLEURS CER 7.1~7.6%), OpenMDW-1.1.

- **선결 게이트(품질)**: fixture 전체에서 한국어 CER 이 faster-whisper 대비 **+2%p 이내**.
  이걸 못 넘으면 속도와 무관하게 탈락한다. 알아듣지 못하면 빠를 이유가 없다.
- **채택**: 아래 둘 중 하나
  - 4세션 p50 `asr_final` ≤ **0.62s** (기준선 0.89s 대비 30% 개선), 또는
  - `asr_final` 이 기준선 ±10% 이내이면서 **ASR GPU 점유가 2GB 이상 감소**
    (남는 메모리를 TTS 동시성에 쓸 수 있으므로 이것도 실질 개선이다)
- **부가 관찰**: `vad_to_asr_partial` — 진짜 스트리밍이면 여기서 큰 폭의 개선이 나와야 한다.

### C. Smart Turn v3 (semantic endpointing)

현재는 침묵 길이만 보고 턴 종료를 판정한다. 8M 파라미터, BSD-2, 한국어 포함 23개 언어,
CPU 추론이라 GPU 를 전혀 쓰지 않는다 — 다른 실험과 진짜 병렬로 돌릴 수 있는 유일한 후보다.

기존 지표로는 잴 수 없어 **판정 세트를 새로 만든다**: 완결 발화 10개 + 미완결 발화 10개
(말끝을 흐리거나 중간에 숨을 쉬는 한국어 발화).

- **채택**: 현행 침묵 임계값 대비
  - **false-interrupt rate**(미완결인데 턴 종료로 판정) **50% 이상 감소**, 그리고
  - **endpoint latency**(실제 발화 종료 → 턴 확정) 증가가 **+100ms 이내**
- **비용 게이트**: CPU 추론 p95 ≤ **50ms**. 이걸 넘으면 barge-in 반응성을 해친다.
- 주의: 두 지표는 트레이드오프 관계라 한쪽만 좋아진 건 채택이 아니다.

### D. LocalAgreement-2 정책

whisper 를 유지한 채 중복 디코딩만 제거하는 최소 변경. **B 가 품질 게이트에서 탈락했을 때의
백업 경로**이므로, B 가 채택되면 이 실험은 돌리지 않고 그 사실을 기록한다.

- **채택**: CER 악화 없이(±0.5%p) 4세션 p50 `asr_final` **20% 이상 개선**(≤ 0.71s),
  또는 ASR 연산량(전사 호출 횟수 × 오디오 길이) **40% 이상 감소**

## 제외한 후보와 이유

- **SimulStreaming (AlignAtt)** — 현 SOTA 스트리밍 정책이지만 PolyForm Noncommercial 이라
  이 레포의 라이선스 1차 필터(상업 이용 가능)에 걸린다. 비교 참고용으로만 인용한다.
- **LiveKit turn-detector** — 한국어 지원(0.1B, 14개 언어)이지만 LiveKit Model License 라
  같은 이유로 후순위. Smart Turn v3 가 BSD-2 로 같은 일을 한다.
- **speculative decoding / EAGLE 등 LLM 최적화** — `llm_ttft` 가 세션 수와 무관하게 0.04s 로
  평평했다. 병목이 아닌 곳을 최적화할 이유가 없다.
- **Kokoro TTS** — 처리량은 최상위권이나 한국어 보이스가 없다.

## 결과

| 후보 | 상태 | 주 지표 | 판정 |
|---|---|---|---|
| A. CosyVoice 가속 | 미실행 | | |
| B. Nemotron ASR | 미실행 | | |
| C. Smart Turn v3 | 미실행 | | |
| D. LocalAgreement-2 | B 결과 대기 | | |

## 수정 이력

### 2026-08-19 — A 후보의 GPU 예산 문제 (측정 전 발견)

A 구현 중 upstream 코드에서 확인된 사실: `CosyVoice2Model.load_vllm()` 안에
`gpu_memory_utilization=0.2` 가 **하드코딩**되어 있다. RTX 5090 기준 약 6.5GB 를
추가로 요구하는데, 지금 스택은 이미 31.3/32.6GB 를 쓰고 있어 그대로는 OOM 이다.
즉 A 를 측정하려면 Qwen3-8B 서버의 `--gpu-memory-utilization` 을 0.62 에서 낮춰야 한다.

이건 임계값이 아니라 **측정 프로토콜**의 문제다. GPU 예산이 다른 두 구성을 비교하면
"가속이 효과 있었나"와 "메모리를 더 줬나"가 섞인다. 따라서:

- 기준선을 A 와 **동일한 GPU 예산**으로 한 번 더 측정해 `results/baseline-equal-budget-*.json`
  으로 남긴다. A 의 판정은 이 동일 예산 기준선과 비교한다.
- 원래 임계값(4세션 p50 `tts_ttfa` ≤ 14.80s)은 **절대값으로 유지**한다. 예산을 줄여서
  기준선이 나빠졌다고 통과 문턱까지 같이 낮추면 판정이 무의미해진다.
- 따라서 A 는 두 조건을 모두 만족해야 채택한다: 절대값 14.80s 이하, 그리고 동일 예산
  기준선 대비 30% 이상 개선.

함께 기록해 둘 upstream 제약 (측정 시 반영):

- `fp16` 는 정밀도만이 아니라 TRT plan **파일명**을 고른다
  (`flow.decoder.estimator.{fp16|fp32}.mygpu.plan`). 미리 빌드한 plan 과 `tts.fp16` 이
  어긋나면 모델 로드 중에 onnx→trt 빌드가 조용히 시작돼 첫 세션 안에서 수 분이 날아간다.
  `tts_ttfa` 가 통째로 오염되므로 반드시 일치시킬 것.
- upstream 이 CosyVoice3 의 fp16 TRT 를 경고하고 있고(`DiT tensorRT fp16 engine have some
  performance issue`), 공식 예제도 `load_trt=True, load_vllm=True, fp16=False` 를 쓴다.
  우리 로컬 설정은 `fp16: true` 라 TRT 구성은 `fp16: false` 로 가야 하는데, 이 역시
  기준선과 다른 조건이므로 결과에 명시한다.
- `~/venvs/cosy` 에는 tensorrt 도 vllm 도 없다(setup 스크립트가 의도적으로 제외).
  두 구성 모두 측정 전에 별도 환경 준비가 필요하다.
