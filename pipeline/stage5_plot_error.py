"""
Stage 5 – Visualization
Plots Epoch vs Training Loss (Error) and saves the figure.
"""

import os
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np

PLOT_PATH = "epoch_vs_error.png"


def run(epoch_losses: list, mse: float = None, accuracy: float = None):
    epochs = list(range(1, len(epoch_losses) + 1))
    losses = epoch_losses

    fig, ax = plt.subplots(figsize=(10, 5))

    # Main loss curve
    ax.plot(epochs, losses, color="#2563EB", linewidth=2, label="Training Loss (MSE)")

    # Trend line
    if len(losses) > 2:
        z = np.polyfit(epochs, losses, deg=3)
        p = np.poly1d(z)
        ax.plot(epochs, p(epochs), "--", color="#93C5FD", linewidth=1.5,
                label="Trend (poly-3)")

    # Highlight best epoch
    best_epoch = int(np.argmin(losses)) + 1
    best_loss  = min(losses)
    ax.scatter([best_epoch], [best_loss], color="#DC2626", zorder=5,
               label=f"Best loss {best_loss:.5f} @ epoch {best_epoch}")
    ax.annotate(f"  Min: {best_loss:.5f}", (best_epoch, best_loss),
                fontsize=9, color="#DC2626")

    # Annotations
    info_text = ""
    if mse is not None:
        info_text += f"Final MSE: {mse:.5f}"
    if accuracy is not None:
        info_text += f"   |   Accuracy: {accuracy:.2f}%"
        color = "#16A34A" if accuracy >= 95 else "#DC2626"
        ax.text(0.98, 0.95, info_text, transform=ax.transAxes,
                ha="right", va="top", fontsize=10, color=color,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8))

    ax.set_title("Speech Denoising — Epoch vs Training Error", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"[Stage5] Epoch vs Error plot saved → '{PLOT_PATH}'")
    return PLOT_PATH