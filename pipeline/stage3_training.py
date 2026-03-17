"""
Stage 3 – Model Training
Trains the DenoisingAutoEncoder on (noisy_spec, clean_spec) pairs.
Returns per-epoch training losses and saves the best checkpoint.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

# allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.denoise_model import DenoisingAutoEncoder

# ── Hyper-parameters ──────────────────────────────────────────────────────────
EPOCHS      = 50
BATCH_SIZE  = 64
LR          = 1e-3
VAL_SPLIT   = 0.1
PATIENCE    = 10          # early stopping patience
CHECKPOINT  = "model/best_model.pt"


def run(X: np.ndarray, Y: np.ndarray):
    """
    X, Y: float32 arrays of shape (N, N_FEATURES, FRAMES)
    Returns list of per-epoch mean training losses.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage3] Training on device: {device}")

    # Add channel dim → (N, 1, 257, 64)
    X_t = torch.from_numpy(X[:, np.newaxis, :, :])
    Y_t = torch.from_numpy(Y[:, np.newaxis, :, :])

    # Normalise (per-dataset min-max) to [0, 1]
    x_max = X_t.max().item()
    y_max = Y_t.max().item()
    X_t = X_t / (x_max + 1e-9)
    Y_t = Y_t / (y_max + 1e-9)

    dataset = TensorDataset(X_t, Y_t)
    n_val   = max(1, int(len(dataset) * VAL_SPLIT))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                     generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    model = DenoisingAutoEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch    = 0
    no_improve    = 0
    epoch_losses  = []

    os.makedirs(os.path.dirname(CHECKPOINT) if os.path.dirname(CHECKPOINT) else ".", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= n_train

        # ---- Validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * xb.size(0)
        val_loss /= n_val

        scheduler.step(val_loss)
        epoch_losses.append(train_loss)

        print(f"  Epoch [{epoch:3d}/{EPOCHS}]  "
              f"Train Loss: {train_loss:.6f}  Val Loss: {val_loss:.6f}")

        # ---- Checkpoint ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            no_improve    = 0
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "val_loss":   val_loss,
                "x_max":      x_max,
                "y_max":      y_max,
            }, CHECKPOINT)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [Stage3] Early stopping at epoch {epoch} "
                      f"(best val loss {best_val_loss:.6f} at epoch {best_epoch})")
                break

    print(f"[Stage3] Training complete. Best checkpoint: '{CHECKPOINT}'")
    return epoch_losses