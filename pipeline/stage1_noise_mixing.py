"""
Stage 1 – Noise Mixing
Takes clean speech discovered by audio_loader (LibriSpeech nested structure)
and mixes blower noise using:

    NoisySpeech = CleanSpeech + α × Noise   (α = 0.3)

Saves mixed audio as WAV to data/noisy_speech/.
"""

import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.audio_loader import collect_flac_files, load_audio, describe_dataset, SAMPLE_RATE

ALPHA     = 0.3
MAX_FILES = 200     # set to None to process the entire dataset


# --------------------------------------------------------------------------- #
#  Blower-noise source                                                          #
# --------------------------------------------------------------------------- #

def _load_or_synthesise_noise(noise_path: str, length: int) -> np.ndarray:
    """
    Load blower noise from *noise_path*, or synthesise pink fan noise if the
    file does not exist.  Returns an array exactly *length* samples long.
    """
    if os.path.exists(noise_path):
        print(f"  [Stage1] Loading blower noise from '{noise_path}' ...")
        noise, _ = load_audio(noise_path, sample_rate=SAMPLE_RATE)
    else:
        print(f"  [Stage1] '{noise_path}' not found - generating synthetic fan noise.")
        noise = _synthesise_fan_noise(max(length, SAMPLE_RATE * 10))
        os.makedirs(os.path.dirname(noise_path) or ".", exist_ok=True)
        sf.write(noise_path, noise, SAMPLE_RATE)
        print(f"  [Stage1] Synthetic noise saved to '{noise_path}'.")

    # Tile to requested length
    if len(noise) < length:
        repeats = int(np.ceil(length / len(noise)))
        noise   = np.tile(noise, repeats)
    return noise[:length].astype(np.float32)


def _synthesise_fan_noise(length: int) -> np.ndarray:
    """Broadband pink-ish fan / blower noise (deterministic seed=42)."""
    rng   = np.random.default_rng(42)
    white = rng.standard_normal(length).astype(np.float32)
    pink  = np.cumsum(white)
    pink -= pink.mean()
    pink /= (np.abs(pink).max() + 1e-9)
    noise  = 0.5 * white / (np.abs(white).max() + 1e-9) + 0.5 * pink
    noise /= (np.abs(noise).max() + 1e-9)
    return noise.astype(np.float32)


# --------------------------------------------------------------------------- #
#  Public entry point                                                           #
# --------------------------------------------------------------------------- #

def run(clean_dir: str, noise_path: str, noisy_dir: str):
    """
    Parameters
    ----------
    clean_dir  : root data directory that contains LibriSpeech/dev-clean/...
                 e.g. "data"  or  "data/LibriSpeech"
    noise_path : path to a blower noise WAV (auto-generated if missing)
    noisy_dir  : output directory for noisy WAV files

    Returns
    -------
    (clean_files, noisy_dir)
    """
    os.makedirs(noisy_dir, exist_ok=True)

    # -- Discover all clean speech files ------------------------------------
    print(f"[Stage1] Scanning '{clean_dir}' for LibriSpeech audio ...")
    clean_files = collect_flac_files(clean_dir, max_files=MAX_FILES)
    describe_dataset(clean_files)

    # -- Build a long noise buffer ------------------------------------------
    ref_audio, _ = load_audio(clean_files[0], sample_rate=SAMPLE_RATE)
    noise_buffer  = _load_or_synthesise_noise(
        noise_path, length=len(ref_audio) * len(clean_files)
    )

    # -- Mix each clean file with a unique noise slice ----------------------
    print(f"[Stage1] Mixing alpha={ALPHA} noise into {len(clean_files)} files ...")
    skipped = 0

    for idx, fpath in enumerate(clean_files):
        out_name = f"noisy_{idx:05d}.wav"
        out_path = os.path.join(noisy_dir, out_name)

        if os.path.exists(out_path):
            skipped += 1
            continue

        clean, _ = load_audio(fpath, sample_rate=SAMPLE_RATE)
        n = len(clean)

        # Deterministic non-overlapping noise slice per file
        offset        = (idx * n) % len(noise_buffer)
        noise_segment = noise_buffer[offset: offset + n]
        if len(noise_segment) < n:
            noise_segment = np.concatenate([
                noise_segment,
                noise_buffer[: n - len(noise_segment)]
            ])

        noisy = clean + ALPHA * noise_segment

        # Peak-normalise to prevent clipping
        peak = np.abs(noisy).max()
        if peak > 1.0:
            noisy /= peak

        sf.write(out_path, noisy.astype(np.float32), SAMPLE_RATE)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(clean_files):
            print(f"  {idx + 1:>5}/{len(clean_files)} files mixed ...")

    total_new = len(clean_files) - skipped
    print(f"[Stage1] Done.  {total_new} new files written, "
          f"{skipped} already existed -> '{noisy_dir}'")

    return clean_files, noisy_dir