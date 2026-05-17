"""
src/train_utils.py — pętle treningowe i predykcja.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def evaluate_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Oblicza średnią stratę na zbiorze bez propagacji wstecznej."""
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            losses.append(criterion(logits, yb).item())
    return float(np.mean(losses)) if losses else float("nan")


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    dev_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int = 25,
    patience: int = 4,
    lr: float = 1e-3,
) -> tuple[list[float], list[float]]:
    """
    Trenuje model z Early Stopping.

    Zwraca:
        (hist_train, hist_dev) — listy strat per epoka.
    """
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_state: dict | None = None
    best_dev_loss = float("inf")
    bad_epochs = 0
    hist_train: list[float] = []
    hist_dev: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))
        dev_loss = evaluate_loss(model, dev_loader, criterion, device)

        hist_train.append(train_loss)
        hist_dev.append(dev_loss)

        print(
            f"  Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f}"
        )

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [Early Stopping] Brak poprawy przez {patience} epoki.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Załadowano najlepszy checkpoint (dev_loss={best_dev_loss:.4f})")

    return hist_train, hist_dev


def predict_proba(
    model: nn.Module,
    X_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Zwraca prawdopodobieństwa klasy pozytywnej."""
    model.eval()
    X_tensor = torch.from_numpy(X_np).to(device)
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs
