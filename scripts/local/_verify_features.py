"""smart_turn.log_mel_features 가 upstream WhisperFeatureExtractor와 같은지 대조.

레포 런타임에는 transformers를 넣지 않으므로 이 스크립트만 별도 임시 환경에서
돌린다 (scripts/local/turn_eval_wsl.sh --verify-features).
"""

from __future__ import annotations

import numpy as np
from transformers import WhisperFeatureExtractor

from nobody_stream.turn.smart_turn import SAMPLE_RATE, fit_window, log_mel_features

extractor = WhisperFeatureExtractor(chunk_length=8)
rng = np.random.default_rng(0)

worst = 0.0
for name, audio in [
    ("random 8s", rng.standard_normal(8 * SAMPLE_RATE).astype(np.float32) * 0.1),
    ("random 3s", rng.standard_normal(3 * SAMPLE_RATE).astype(np.float32) * 0.1),
    ("random 12s", rng.standard_normal(12 * SAMPLE_RATE).astype(np.float32) * 0.1),
    ("silence 8s", np.zeros(8 * SAMPLE_RATE, dtype=np.float32)),
    ("tone 5s", np.sin(2 * np.pi * 220 * np.arange(5 * SAMPLE_RATE) / SAMPLE_RATE).astype("f4")),
]:
    fitted = fit_window(audio)
    ours = log_mel_features(fitted)
    theirs = extractor(
        fitted,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=8 * SAMPLE_RATE,
        truncation=True,
        do_normalize=True,
    ).input_features.squeeze(0)
    diff = float(np.abs(ours - theirs).max())
    worst = max(worst, diff)
    print(f"  {name:<12} shape ours={ours.shape} theirs={theirs.shape} max|diff|={diff:.3e}")

print(f"worst max|diff| = {worst:.3e}")
raise SystemExit(0 if worst < 1e-3 else 1)
