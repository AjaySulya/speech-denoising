"""
main.py - Speech Denoising Pipeline Controller
Runs all 5 stages sequentially.

Dataset layout expected:
    speech_denoising/
    └── data/
        └── LibriSpeech/
            ├── dev-clean/
            │   └── <speaker_id>/
            │       └── <chapter_id>/
            │           └── *.flac
            └── test-clean/     (optional)
                └── ...

Usage:
    python main.py
    python main.py --data-root data
    python main.py --data-root data --noise-file data/blower_noise/fan.wav
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pipeline import (
    stage1_noise_mixing,
    stage2_feature_extraction,
    stage3_training,
    stage4_evaluation,
    stage5_plot_error,
)


def parse_args():
    p = argparse.ArgumentParser(description="Blower-noise speech denoising pipeline")
    p.add_argument(
        "--data-root",
        default="data",
        help=(
            "Root data folder that contains LibriSpeech/dev-clean/... "
            "(default: data)"
        ),
    )
    p.add_argument(
        "--noise-file",
        default="data/blower_noise/fan.wav",
        help="Blower noise WAV file – auto-generated if absent (default: data/blower_noise/fan.wav)",
    )
    p.add_argument(
        "--noisy-dir",
        default="data/noisy_speech",
        help="Output directory for mixed noisy audio (default: data/noisy_speech)",
    )
    p.add_argument(
        "--cache",
        default="data/features.npz",
        help="Path for feature cache .npz file (default: data/features.npz)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Speech Denoising Pipeline")
    print("=" * 60)
    print(f"  Data root  : {os.path.abspath(args.data_root)}")
    print(f"  Noise file : {args.noise_file}")
    print(f"  Noisy dir  : {args.noisy_dir}")
    print(f"  Cache      : {args.cache}")
    print("=" * 60)

    # -- Stage 1: Noise Mixing ----------------------------------------------
    print("\n>>> Stage 1: Noise Mixing")
    clean_files, noisy_dir = stage1_noise_mixing.run(
        clean_dir  = args.data_root,     # e.g. "data" -> finds data/LibriSpeech/dev-clean/...
        noise_path = args.noise_file,
        noisy_dir  = args.noisy_dir,
    )

    # -- Stage 2: Feature Extraction ----------------------------------------
    print("\n>>> Stage 2: Feature Extraction")
    X, Y = stage2_feature_extraction.build_dataset(
        clean_files = clean_files,
        noisy_dir   = noisy_dir,
        cache_path  = args.cache,
    )

    # -- Stage 3: Model Training --------------------------------------------
    print("\n>>> Stage 3: Model Training")
    epoch_losses = stage3_training.run(X, Y)

    # -- Stage 4: Evaluation ------------------------------------------------
    print("\n>>> Stage 4: Evaluation")
    mse, accuracy = stage4_evaluation.run(X, Y)

    # -- Stage 5: Plot ------------------------------------------------------
    print("\n>>> Stage 5: Epoch vs Error Plot")
    plot_path = stage5_plot_error.run(epoch_losses, mse=mse, accuracy=accuracy)

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print(f"  Accuracy  : {accuracy:.2f}%")
    print(f"  MSE       : {mse:.6f}")
    print(f"  Plot      : {plot_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()