"""
Stage 1 – Noise Mixing
Takes clean speech (LibriSpeech) and mixes blower noise using:
    NoisySpeech = CleanSpeech + α × Noise   (α ≈ 0.3)
Saves noisy audio to data/noisy_speech/.
"""

import os
import glob
import numpy as np
import soundfile as sf
import librosa

ALPHA = 0.3
SAMPLE_RATE = 16000
MAX_FILES = 500          # cap for quick experimentation; set None to use all


def load_or_generate_blower_noise(noise_path: str, target_len: int) -> np.ndarray:
    """Load blower noise from file, or synthesise pink-ish fan noise if absent."""
    if os.path.exists(noise_path):
        noise, sr = librosa.load(noise_path, sr=SAMPLE_RATE, mono=True)
    else:
        print(f"  [Stage1] No blower noise file found at '{noise_path}'. "
              "Generating synthetic fan noise.")
        noise = _synthesise_fan_noise(target_len)
        # persist so subsequent runs are deterministic
        os.makedirs(os.path.dirname(noise_path), exist_ok=True)
        sf.write(noise_path, noise, SAMPLE_RATE)

    # tile / trim to match target_len
    if len(noise) < target_len:
        repeats = int(np.ceil(target_len / len(noise)))
        noise = np.tile(noise, repeats)
    return noise[:target_len]


def _synthesise_fan_noise(length: int) -> np.ndarray:
    """Synthesise broadband fan / blower noise (pink noise approximation)."""
    rng = np.random.default_rng(42)
    white = rng.standard_normal(length).astype(np.float32)
    # Simple 1/f shaping via cumulative sum + normalisation (cheap pink noise)
    pink = np.cumsum(white)
    pink -= pink.mean()
    pink /= (np.abs(pink).max() + 1e-9)
    # Blend white + pink for realistic blower character
    noise = 0.5 * white / (np.abs(white).max() + 1e-9) + 0.5 * pink
    noise /= (np.abs(noise).max() + 1e-9)
    return noise.astype(np.float32)


def collect_flac_files(clean_dir: str):
    pattern = os.path.join(clean_dir, "**", "*.flac")
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        # also try .wav
        pattern = os.path.join(clean_dir, "**", "*.wav")
        files = sorted(glob.glob(pattern, recursive=True))
    return files


def run(clean_dir: str, noise_path: str, noisy_dir: str):
    os.makedirs(noisy_dir, exist_ok=True)

    files = collect_flac_files(clean_dir)
    if not files:
        raise FileNotFoundError(
            f"No .flac/.wav files found under '{clean_dir}'. "
            "Please extract dev-clean.tar.gz / test-clean.tar.gz there."
        )

    if MAX_FILES:
        files = files[:MAX_FILES]

    print(f"[Stage1] Mixing noise into {len(files)} clean speech files …")

    # pre-load/generate blower noise once using first file length as reference
    ref_audio, _ = librosa.load(files[0], sr=SAMPLE_RATE, mono=True)
    blower_noise_full = load_or_generate_blower_noise(noise_path, len(ref_audio) * len(files))

    skipped = 0
    for idx, fpath in enumerate(files):
        out_name = f"noisy_{idx:05d}.wav"
        out_path = os.path.join(noisy_dir, out_name)
        if os.path.exists(out_path):
            continue

        clean, _ = librosa.load(fpath, sr=SAMPLE_RATE, mono=True)
        n = len(clean)

        # pick a slice of the big noise array (deterministic per file)
        offset = (idx * n) % len(blower_noise_full)
        noise_segment = blower_noise_full[offset: offset + n]
        if len(noise_segment) < n:
            noise_segment = np.pad(noise_segment, (0, n - len(noise_segment)))

        noisy = clean + ALPHA * noise_segment
        # peak-normalise to avoid clipping
        peak = np.abs(noisy).max()
        if peak > 1.0:
            noisy /= peak

        sf.write(out_path, noisy.astype(np.float32), SAMPLE_RATE)

        if (idx + 1) % 100 == 0:
            print(f"  {idx + 1}/{len(files)} files processed …")

    print(f"[Stage1] Done. Noisy files saved to '{noisy_dir}'. (skipped {skipped} existing)")
    return files, noisy_dir