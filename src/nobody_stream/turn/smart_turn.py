"""Smart Turn v3 기반 semantic endpointing (실험 후보 C).

Silero VAD는 "소리가 났는가"만 본다. 그래서 말끝을 흐리거나 중간에 숨을 쉬면
침묵 임계값이 먼저 만료돼 사용자를 자르고, 반대로 확실히 끝난 발화에서도
임계값만큼은 무조건 기다린다. Smart Turn v3는 전사가 아니라 **파형 자체**를 보고
"이 사람이 말을 마쳤는가"를 확률로 답한다 (Whisper Tiny 인코더 + 선형 분류기, 8M).

## API 출처 (2026-08-19 확인)

- github.com/pipecat-ai/smart-turn 의 `inference.py` / `audio_utils.py`
- HF `pipecat-ai/smart-turn-v3` 의 ONNX 그래프 시그니처를 onnxruntime으로 직접 확인

  | 항목 | 값 |
  |---|---|
  | 오디오 | 16kHz mono float32, [-1, 1] |
  | 창 | 마지막 **8초**. 짧으면 **앞쪽**을 0으로 패딩 (`truncate_audio_to_last_n_seconds`) |
  | 입력 텐서 | `input_features` float32 `(batch, 80, 800)` |
  | 출력 텐서 | `logits` float32 `(batch, 1)` |
  | 판정 | `probability > 0.5` 이면 complete |

출력 텐서 이름이 `logits`지만 sigmoid가 그래프 안에 들어 있어 값 자체가 완결
확률이다 (레포 `inference.py`도 그대로 0.5와 비교한다). 이름만 믿기엔 위험해서
값이 [0, 1] 밖이면 sigmoid를 한 번 더 씌우는 방어 코드를 뒀다.

## 특징 추출을 직접 구현한 이유

레포 `inference.py`는 `transformers.WhisperFeatureExtractor(chunk_length=8)`를 쓴다.
8MB 모델 하나 돌리자고 서빙 프로세스에 transformers를 올릴 이유가 없어서 동일한
log-mel을 numpy로 옮겼다 (`tests/test_smart_turn_features.py`가 아니라
`scripts/local/turn_eval_wsl.sh --verify-features`로 실제 transformers 출력과
대조한다). 파라미터는 Whisper 규약 그대로: n_fft=400, hop=160, mel=80,
slaney mel scale + slaney norm, center/reflect 패딩, `log10` 후 `max-8` 클램프.

의존성: `numpy`, `onnxruntime` (CPU). GPU는 쓰지 않는다.
"""

from __future__ import annotations

import functools
import os
import time

import numpy as np

from nobody_stream.core.interfaces import TurnDetector
from nobody_stream.core.types import TurnDecision

SAMPLE_RATE = 16_000
WINDOW_S = 8.0
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
INPUT_NAME = "input_features"


def _hz_to_mel(freq: np.ndarray) -> np.ndarray:
    """Slaney mel scale (Whisper가 쓰는 쪽. HTK와 값이 다르다)."""
    mels = 3.0 * freq / 200.0
    log_region = freq >= 1000.0
    mels[log_region] = 15.0 + np.log(freq[log_region] / 1000.0) * (27.0 / np.log(6.4))
    return mels


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    freq = 200.0 * mels / 3.0
    log_region = mels >= 15.0
    freq[log_region] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mels[log_region] - 15.0))
    return freq


@functools.lru_cache(maxsize=1)
def mel_filter_bank() -> np.ndarray:
    """(201, 80) 삼각 필터뱅크. transformers `mel_filter_bank(norm="slaney")`와 동일."""
    num_bins = 1 + N_FFT // 2
    mel_edges = np.linspace(
        _hz_to_mel(np.array([0.0]))[0], _hz_to_mel(np.array([8000.0]))[0], N_MELS + 2
    )
    edges = _mel_to_hz(mel_edges)
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, num_bins)

    diff = np.diff(edges)
    slopes = edges[np.newaxis, :] - fft_freqs[:, np.newaxis]  # (201, 82)
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    # slaney 정규화: 필터 폭으로 나눠 대역폭에 따른 에너지 편차를 없앤다
    filters *= (2.0 / (edges[2:] - edges[:-2]))[np.newaxis, :]
    return filters.astype(np.float32)


def fit_window(samples: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    """마지막 window_s 초만 남긴다. 짧으면 **앞쪽**을 0으로 채운다.

    앞쪽 패딩은 upstream 규약이다: 모델은 창의 오른쪽 끝을 "지금"으로 보고
    학습됐으므로 뒤를 채우면 발화가 한참 전에 끝난 것처럼 보인다.
    """
    target = int(window_s * SAMPLE_RATE)
    if len(samples) > target:
        return samples[-target:]
    if len(samples) < target:
        return np.pad(samples, (target - len(samples), 0))
    return samples


def log_mel_features(samples: np.ndarray) -> np.ndarray:
    """(80, 800) Whisper log-mel. 입력은 정확히 8초(128000 샘플)여야 한다."""
    # WhisperFeatureExtractor(do_normalize=True)는 mel이 아니라 파형에 적용된다.
    # 패딩된 0까지 포함해 정규화하는 것이 upstream 동작이다 (attention_mask가 전부 1).
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)

    window = np.hanning(N_FFT + 1)[:-1]  # periodic hann
    padded = np.pad(samples, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, N_FFT),
        strides=(padded.strides[0] * HOP_LENGTH, padded.strides[0]),
    )
    power = np.abs(np.fft.rfft(frames * window, n=N_FFT, axis=-1)) ** 2  # (801, 201)

    mel = power @ mel_filter_bank()  # (801, 80)
    log_spec = np.log10(np.clip(mel.T, 1e-10, None))[:, :-1]  # (80, 800), 마지막 프레임 버림
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def pcm16_to_float32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


class SmartTurnDetector(TurnDetector):
    """ONNX(CPU) Smart Turn v3 추론기.

    스레드 수를 1로 고정한다. 서빙 프로세스에는 이미 ASR/TTS worker가 붙어 있어
    여기서 코어를 더 잡으면 8ms 아끼려다 GPU 파이프라인 스케줄링을 흔든다.
    """

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.5,
        window_s: float = WINDOW_S,
        num_threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        model_path = os.path.expanduser(model_path)  # 설정 파일의 ~/models/... 를 살린다
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.model_path = model_path
        self.threshold = threshold
        self.window_s = window_s
        self.session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        names = {i.name for i in self.session.get_inputs()}
        if INPUT_NAME not in names:
            raise ValueError(f"{model_path}: expected input '{INPUT_NAME}', got {sorted(names)}")

    def predict(self, audio: bytes, sample_rate: int = SAMPLE_RATE) -> TurnDecision:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"smart-turn is 16kHz-only, got {sample_rate}Hz")
        started = time.perf_counter()
        samples = pcm16_to_float32(audio)
        features = log_mel_features(fit_window(samples, self.window_s))[np.newaxis, :, :]
        raw = float(self.session.run(None, {INPUT_NAME: features})[0].reshape(-1)[0])
        # 출력 이름은 logits지만 그래프에 sigmoid가 포함돼 있다. 재양자화/버전 교체로
        # 이 전제가 깨져도 조용히 틀리지 않도록 범위를 확인하고 보정한다.
        probability = raw if 0.0 <= raw <= 1.0 else float(1.0 / (1.0 + np.exp(-raw)))
        return TurnDecision(
            complete=probability > self.threshold,
            probability=probability,
            inference_ms=(time.perf_counter() - started) * 1000.0,
            audio_duration=len(samples) / SAMPLE_RATE,
        )
