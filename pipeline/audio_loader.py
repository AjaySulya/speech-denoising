"""
pipeline/audio_loader.py
------------------------
Handles loading audio files from the exact LibriSpeech nested folder structure:

    data/
    └── LibriSpeech/
        ├── dev-clean/
        │   └── <speaker_id>/
        │       └── <chapter_id>/
        │           ├── <speaker>-<chapter>-<utt>.flac
        │           └── ...
        └── test-clean/          (optional, also scanned if present)
            └── <speaker_id>/
                └── <chapter_id>/
                    └── *.flac

Usage
-----
    from pipeline.audio_loader import collect_flac_files, load_audio, describe_dataset

    files = collect_flac_files("data")          # auto-finds LibriSpeech root
    audio, sr = load_audio(files[0])            # returns (np.ndarray, 16000)
    describe_dataset(files)                     # prints summary table
"""

import os
import glob
import numpy as np
import soundfile as sf
from collections import defaultdict
from typing import List, Tuple, Optional

# --------------------------------------------------------------------------- #
#  Constants                                                                    #
# --------------------------------------------------------------------------- #
SAMPLE_RATE    = 16_000          # resample everything to 16 kHz
LIBRISPEECH_SUBSETS = [          # subsets to scan, in priority order
    "dev-clean",
    "test-clean",
    "train-clean-100",
    "train-clean-360",
]


# --------------------------------------------------------------------------- #
#  Public API                                                                   #
# --------------------------------------------------------------------------- #

def collect_flac_files(
    data_root: str,
    max_files: Optional[int] = None,
    subsets: Optional[List[str]] = None,
) -> List[str]:
    """
    Recursively discover all .flac (and .wav) files inside *data_root*.

    Handles all of the following layouts automatically:

      Layout A – extracted tar with LibriSpeech prefix (most common):
          data/LibriSpeech/dev-clean/<spk>/<chap>/*.flac

      Layout B – subset extracted directly:
          data/dev-clean/<spk>/<chap>/*.flac

      Layout C – files placed flat or one level deep:
          data/clean_speech/*.flac
          data/clean_speech/<subdir>/*.flac

    Parameters
    ----------
    data_root : str
        Top-level data directory (e.g. "data" or "data/clean_speech").
    max_files : int, optional
        Cap the returned list at this many files.
    subsets : list[str], optional
        Which LibriSpeech subsets to include.  Defaults to
        ``["dev-clean", "test-clean"]``.

    Returns
    -------
    list[str]
        Sorted absolute paths to every discovered audio file.
    """
    if subsets is None:
        subsets = ["dev-clean", "test-clean"]

    data_root = os.path.abspath(data_root)
    found: List[str] = []

    # ── Strategy 1: look for known LibriSpeech subset directories ──────────
    candidate_roots = _find_librispeech_roots(data_root, subsets)
    for root in candidate_roots:
        found.extend(_scan_dir(root))

    # ── Strategy 2: fall back – scan the whole data_root recursively ───────
    if not found:
        found = _scan_dir(data_root)

    if not found:
        raise FileNotFoundError(
            f"\n[AudioLoader] No .flac or .wav files found under '{data_root}'.\n"
            f"Expected structure:\n"
            f"  {data_root}/\n"
            f"  └── LibriSpeech/\n"
            f"      └── dev-clean/\n"
            f"          └── <speaker_id>/\n"
            f"              └── <chapter_id>/\n"
            f"                  └── *.flac\n"
            f"\nPlease extract dev-clean.tar.gz (and/or test-clean.tar.gz) "
            f"into '{data_root}'."
        )

    # deduplicate and sort
    found = sorted(set(found))

    if max_files:
        found = found[:max_files]

    return found


def load_audio(
    path: str,
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, int]:
    """
    Load a single audio file (.flac or .wav) and return (waveform, sr).

    The waveform is:
      - resampled to *sample_rate* (default 16 kHz)
      - converted to mono float32
      - peak-normalised to [-1, 1]

    Parameters
    ----------
    path        : str   – path to .flac or .wav file
    sample_rate : int   – target sample rate

    Returns
    -------
    (np.ndarray[float32], int)
    """
    audio, original_sr = sf.read(path, dtype="float32", always_2d=False)

    # Convert stereo → mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if original_sr != sample_rate:
        audio = _resample(audio, original_sr, sample_rate)

    # Peak-normalise
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak

    return audio.astype(np.float32), sample_rate


def describe_dataset(files: List[str]) -> None:
    """
    Print a human-readable summary of the discovered dataset.

    Shows total file count, speaker count, duration estimate, and a
    per-subset breakdown.
    """
    speakers:  defaultdict = defaultdict(int)
    subsets_found: defaultdict = defaultdict(int)

    for f in files:
        parts = _split_librispeech_path(f)
        if parts:
            subset, speaker, chapter = parts
            subsets_found[subset] += 1
            speakers[speaker] += 1
        else:
            subsets_found["(unknown)"] += 1

    # Rough duration: LibriSpeech utterances average ~7 s
    est_hours = len(files) * 7 / 3600

    print("\n" + "─" * 55)
    print("  LibriSpeech Dataset Summary")
    print("─" * 55)
    print(f"  Total audio files  : {len(files):,}")
    print(f"  Unique speakers    : {len(speakers):,}")
    print(f"  Estimated duration : ~{est_hours:.1f} hours")
    print()
    print("  Subset breakdown:")
    for subset, count in sorted(subsets_found.items()):
        print(f"    {subset:<22s}  {count:>6,} files")
    print("─" * 55 + "\n")


# --------------------------------------------------------------------------- #
#  Internal helpers                                                             #
# --------------------------------------------------------------------------- #

def _find_librispeech_roots(data_root: str, subsets: List[str]) -> List[str]:
    """
    Search *data_root* for directories matching known LibriSpeech subset names.
    Returns all found subset directories (e.g. …/LibriSpeech/dev-clean).
    """
    roots = []
    for dirpath, dirnames, _ in os.walk(data_root):
        for d in dirnames:
            if d in subsets:
                roots.append(os.path.join(dirpath, d))
        # Don't descend further than 4 levels – the structure is shallow
        depth = dirpath.replace(data_root, "").count(os.sep)
        if depth >= 4:
            dirnames.clear()
    return roots


def _scan_dir(directory: str) -> List[str]:
    """Return all .flac and .wav files under *directory* (recursive)."""
    files = []
    for ext in ("*.flac", "*.FLAC", "*.wav", "*.WAV"):
        files.extend(glob.glob(
            os.path.join(directory, "**", ext), recursive=True
        ))
    return files


def _split_librispeech_path(path: str):
    """
    Parse a LibriSpeech path and return (subset, speaker_id, chapter_id).
    Returns None if the path doesn't match the expected pattern.

    Expected pattern:
        …/<subset>/<speaker_id>/<chapter_id>/<filename>.flac
    """
    parts = path.replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if part in LIBRISPEECH_SUBSETS and i + 3 < len(parts):
            subset   = part
            speaker  = parts[i + 1]
            chapter  = parts[i + 2]
            return subset, speaker, chapter
    return None


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Lightweight resampling using scipy (no librosa dependency here)."""
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(orig_sr, target_sr)
        return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)
    except ImportError:
        # Fallback: crude linear resampling (less accurate but zero deps)
        duration   = len(audio) / orig_sr
        n_samples  = int(duration * target_sr)
        old_idx    = np.linspace(0, len(audio) - 1, n_samples)
        return np.interp(old_idx, np.arange(len(audio)), audio).astype(np.float32)