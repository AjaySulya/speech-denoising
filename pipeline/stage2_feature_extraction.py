"""
Stage 2 – Feature Extraction
Converts audio signals to log-magnitude STFT spectrograms.
Returns paired (noisy_spec, clean_spec) numpy arrays ready for training.
"""

import os
import glob
import numpy as np
import librosa

# STFT hyper-parameters
SAMPLE_RATE = 16000
N_FFT       = 512
HOP_LENGTH  = 128
WIN_LENGTH  = 512
FRAMES      = 64          # fixed temporal context per sample
N_FEATURES  = N_FFT // 2 + 1   # 257


def _load_spectrogram(path: str) -> np.ndarray:
    """Load audio and return log-magnitude spectrogram (freq × time)."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH,
                             win_length=WIN_LENGTH))
    log_S = np.log1p(S).astype(np.float32)
    return log_S   # shape: (N_FEATURES, T)


def _slice_frames(spec: np.ndarray, frames: int = FRAMES):
    """Slice spectrogram into non-overlapping chunks of `frames` columns."""
    _, T = spec.shape
    chunks = []
    for start in range(0, T - frames + 1, frames):
        chunks.append(spec[:, start: start + frames])  # (257, frames)
    return chunks


def build_dataset(clean_files, noisy_dir: str, cache_path: str = "data/features.npz"):
    """
    Build matched (noisy, clean) spectrogram pairs.
    Caches to cache_path to avoid re-computation.
    """
    if os.path.exists(cache_path):
        print(f"[Stage2] Loading cached features from '{cache_path}' …")
        data = np.load(cache_path)
        return data["X"], data["Y"]

    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)

    noisy_files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
    n = min(len(clean_files), len(noisy_files))
    print(f"[Stage2] Extracting features from {n} file pairs …")

    X_list, Y_list = [], []
    for i in range(n):
        try:
            clean_spec = _load_spectrogram(clean_files[i])
            noisy_spec = _load_spectrogram(noisy_files[i])
        except Exception as e:
            print(f"  Warning: skipping pair {i} – {e}")
            continue

        # ensure same shape
        T = min(clean_spec.shape[1], noisy_spec.shape[1])
        clean_spec = clean_spec[:, :T]
        noisy_spec = noisy_spec[:, :T]

        for c, n_c in zip(_slice_frames(clean_spec), _slice_frames(noisy_spec)):
            Y_list.append(c)   # target  (clean)
            X_list.append(n_c)  # input  (noisy)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} files …")

    X = np.array(X_list, dtype=np.float32)  # (N, 257, FRAMES)
    Y = np.array(Y_list, dtype=np.float32)

    np.savez_compressed(cache_path, X=X, Y=Y)
    print(f"[Stage2] Feature cache saved. Dataset shape: X={X.shape}, Y={Y.shape}")
    return X, Y