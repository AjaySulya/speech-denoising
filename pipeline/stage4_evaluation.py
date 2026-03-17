"""
Stage 4 – Evaluation
Loads the best checkpoint and evaluates on the full dataset.
Accuracy = (1 − MSE) × 100   (target ≥ 95 %)
Also performs waveform reconstruction and saves a denoised sample.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import soundfile as sf
import librosa

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.denoise_model import DenoisingAutoEncoder

CHECKPOINT  = "model/best_model.pt"
SAMPLE_RATE = 16000
N_FFT       = 512
HOP_LENGTH  = 128
DENOISED_OUT = "data/denoised_sample.wav"


def _spec_to_audio(log_spec: np.ndarray) -> np.ndarray:
    """Convert log-magnitude spectrogram back to waveform (Griffin-Lim)."""
    mag = np.expm1(log_spec)                  # invert log1p
    audio = librosa.griffinlim(mag, n_iter=32, hop_length=HOP_LENGTH, n_fft=N_FFT)
    return audio.astype(np.float32)


def run(X: np.ndarray, Y: np.ndarray):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"Checkpoint not found: '{CHECKPOINT}'")

    ckpt  = torch.load(CHECKPOINT, map_location=device)
    x_max = ckpt["x_max"]
    y_max = ckpt["y_max"]

    model = DenoisingAutoEncoder().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    X_t = torch.from_numpy(X[:, np.newaxis, :, :]) / (x_max + 1e-9)
    Y_t = torch.from_numpy(Y[:, np.newaxis, :, :]) / (y_max + 1e-9)

    criterion = nn.MSELoss()

    BATCH = 256
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), BATCH):
            xb = X_t[i: i + BATCH].to(device)
            preds.append(model(xb).cpu())
    preds = torch.cat(preds, dim=0)

    mse = criterion(preds, Y_t).item()
    accuracy = (1.0 - mse) * 100.0

    print(f"\n[Stage4] Evaluation Results")
    print(f"         MSE      : {mse:.6f}")
    print(f"         Accuracy : {accuracy:.2f}%")

    if accuracy >= 95.0:
        print("         ✅ Target accuracy (≥95%) ACHIEVED!")
    else:
        print("         ⚠️  Accuracy below 95%. Consider more epochs or data.")

    # ── Save a denoised audio sample ────────────────────────────────────────
    try:
        # Use first prediction; squeeze channel, un-normalise, convert to audio
        pred_spec = (preds[0, 0].numpy() * y_max).astype(np.float32)
        audio_out = _spec_to_audio(pred_spec)
        peak = np.abs(audio_out).max()
        if peak > 0:
            audio_out /= peak
        os.makedirs(os.path.dirname(DENOISED_OUT) if os.path.dirname(DENOISED_OUT) else ".", exist_ok=True)
        sf.write(DENOISED_OUT, audio_out, SAMPLE_RATE)
        print(f"[Stage4] Denoised audio sample saved → '{DENOISED_OUT}'")
    except Exception as e:
        print(f"[Stage4] Warning: could not save denoised audio – {e}")

    return mse, accuracy