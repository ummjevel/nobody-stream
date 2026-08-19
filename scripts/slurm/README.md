# Slurm scripts — Qwen3-Omni E2E 트랙

## 1회성 환경 준비 (로그인 노드)

```bash
python -m venv ~/venvs/vllm-omni
source ~/venvs/vllm-omni/bin/activate
pip install -U vllm-omni openai
# 설치 방법이 바뀌었을 수 있으니 안 되면 공식 문서 확인:
# https://docs.vllm.ai/projects/vllm-omni/  /  https://github.com/QwenLM/Qwen3-Omni

# (선택) 모델을 미리 받아두면 잡 시작이 빨라진다 (~70GB)
export HF_HOME=/scratch/$USER/hf-cache   # 클러스터 공유 스토리지에
huggingface-cli download Qwen/Qwen3-Omni-30B-A3B-Instruct
```

`HF_HOME`을 홈이 아닌 대용량 스토리지로 잡는 것 권장 (BF16 웨이트 ~70GB).
sbatch 제출 전에 셸에 export 해두거나 스크립트 상단에 추가.

## 스모크 테스트 (서버 기동 → 테스트 → 종료, self-contained)

```bash
cd nobody-stream
sbatch scripts/slurm/qwen3_omni_smoke.sbatch

# FP8 체크포인트로 (동시성 실험 대비, VRAM 절약)
QWEN_OMNI_MODEL=Qwen/Qwen3-Omni-30B-A3B-Instruct-FP8 \
    sbatch scripts/slurm/qwen3_omni_smoke.sbatch

# 오디오 입력(진짜 S2S)까지 테스트
AUDIO_FIXTURE=fixtures/hello_ko.wav sbatch scripts/slurm/qwen3_omni_smoke.sbatch
```

결과: `results/e2e_smoke-<jobid>.json` (TTFT/TTFA/RTF) + `.wav` (한국어 음성 출력 확인용),
서버 로그는 `logs/vllm-omni-<jobid>.log`.

## 서버만 장시간 띄우기 (인터랙티브 실험용)

```bash
sbatch scripts/slurm/qwen3_omni_serve.sbatch
squeue -u $USER            # 배정된 노드 확인
# 노트북/로컬에서: python benchmarks/e2e_smoke.py --base-url http://<node>:8091/v1

# Phase 3 동시성: 2 GPU tensor parallel
sbatch --gres=gpu:2 --export=ALL,TP=2 scripts/slurm/qwen3_omni_serve.sbatch
```

## Phase 3 — cascade 동시 세션 측정

```bash
sbatch scripts/slurm/cascade_concurrency.sbatch          # 1/10/50 세션
SESSIONS="1 5 20" sbatch scripts/slurm/cascade_concurrency.sbatch
```

vLLM + WebSocket 서버를 한 잡에서 띄우고 벤치까지 돌린 뒤 정리한다.
결과는 `results/concurrency-<jobid>.json`.

이 잡에는 cascade 스택(faster-whisper/CosyVoice)이 설치된 venv가 필요하다
(`VENV=...`로 지정). 로컬 구성 방법은 `scripts/local/README.md` 참고.

**확인할 가설**: 로컬 5090 실측에서 TTS가 유일한 동시성 병목이었고 LLM TTFT는
세션 수와 무관하게 평평했다. H100에서도 같은 형태인지, 아니면 절대 성능이
올라가며 병목이 옮겨가는지가 관심사다.

## 클러스터별 조정 포인트

- `--partition` / `--account` / `--qos`: 스크립트의 `#SBATCH` 블록에 추가
- `VENV`: venv 경로가 다르면 `VENV=/path sbatch ...`
- 방화벽/노드 접근 정책상 로그인 노드에서 compute 노드 포트가 안 열리면
  `ssh -L 8091:<node>:8091 <login-node>` 터널링
