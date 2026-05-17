"""
train.py — Sport Text Classification: ball / no-ball
======================================================
Automatycznie pobiera dane, trenuje Word2Vec + FeedForwardNet z Early Stopping
i zapisuje predykcje dla test-A do pliku pred_testA_ffnn_w2v.tsv.

Użycie:
    python train.py [--epochs 25] [--patience 4] [--batch-size 128] [--w2v-dim 200]
"""

import argparse
import gzip
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
# ---------------------------------------------------------------------------
# 0. Reprodukowalność
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Pobieranie i wykrywanie danych
# ---------------------------------------------------------------------------
CANDIDATE_ROOTS = [
    Path("data/sport-text-classification-ball-isi-public"),
    Path("data/sport-text-classification-ball-ISI-public"),
    Path("sport-text-classification-ball-isi-public"),
    Path("sport-text-classification-ball-ISI-public"),
    Path("sport_dataset_master/sport-text-classification-ball-isi-public"),
    Path("sport_dataset_master/sport-text-classification-ball-ISI-public"),
]

DATASET_URLS = [
    "https://git.wmi.amu.edu.pl/kubapok/sport-text-classification-ball-ISI-public/archive/master.zip",
    "https://git.wmi.amu.edu.pl/kubapok/sport-text-classification-ball-isi-public/archive/master.zip",
]


def find_dataset_root(candidates):
    for c in candidates:
        if (c / "train" / "train.tsv.gz").exists() and (c / "dev-0" / "in.tsv").exists():
            return c
    return None


def download_dataset():
    """Pobiera i rozpakowuje archiwum ze zbiorem danych."""
    archive_path = Path("sport_dataset_master.zip")
    last_error = None

    for url in DATASET_URLS:
        try:
            print(f"  Próba pobrania: {url}")
            urllib.request.urlretrieve(url, archive_path)
            if archive_path.exists() and archive_path.stat().st_size > 0:
                print("  Pobrano pomyślnie.")
                break
        except Exception as exc:
            last_error = exc

    if not archive_path.exists() or archive_path.stat().st_size == 0:
        raise RuntimeError(
            f"Nie udało się pobrać danych. Ostatni błąd: {last_error}\n"
            "Pobierz ręcznie: https://git.wmi.amu.edu.pl/kubapok/sport-text-classification-ball-ISI-public"
        )

    extract_dir = Path("sport_dataset_master")
    extract_dir.mkdir(parents=True, exist_ok=True)
    print("  Rozpakowuję archiwum...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extract_dir)


def get_dataset_root():
    root = find_dataset_root(CANDIDATE_ROOTS)
    if root is None:
        print("[INFO] Nie znaleziono lokalnego zbioru. Pobieram...")
        download_dataset()
        root = find_dataset_root(CANDIDATE_ROOTS)
    if root is None:
        raise RuntimeError("Nie udało się zlokalizować katalogu zbioru po pobraniu.")
    print(f"[INFO] DATASET_ROOT: {root.resolve()}")
    return root


# ---------------------------------------------------------------------------
# 2. Wczytanie danych
# ---------------------------------------------------------------------------
def load_train(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        compression="gzip",
        quoting=3,
        on_bad_lines="skip",
    )
    df = df.dropna()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)
    return df


def load_input(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return pd.DataFrame({"text": lines})


def load_labels(path: Path) -> np.ndarray:
    labels = [
        int(x.strip())
        for x in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if x.strip()
    ]
    return np.array(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# 3. Tokenizacja
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]{2,}")


def tokenize(text: str):
    """Prosta tokenizacja regexem dla języka polskiego."""
    return TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# 4. Reprezentacja dokumentu (Word2Vec)
# ---------------------------------------------------------------------------
def document_vector(tokens, model: Word2Vec, dim: int) -> np.ndarray:
    """Wektor dokumentu = średnia wektorów słów z modelu Word2Vec."""
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Dataset i DataLoader
# ---------------------------------------------------------------------------
class NumpyDataset(torch.utils.data.Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = torch.from_numpy(X)
        self.y = None if y is None else torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# 6. Architektura sieci
# ---------------------------------------------------------------------------
class FeedForwardNet(nn.Module):
    """
    Prosta sieć feed-forward do klasyfikacji binarnej.

    Architektura:
        Linear(in_dim → 128) → ReLU → Dropout(0.25)
        Linear(128 → 64)     → ReLU → Dropout(0.20)
        Linear(64 → 1)
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


# ---------------------------------------------------------------------------
# 7. Trening / ewaluacja
# ---------------------------------------------------------------------------
def evaluate_loss(model: nn.Module, loader, criterion) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            losses.append(criterion(logits, yb).item())
    return float(np.mean(losses)) if losses else float("nan")


def train_model(
    model: nn.Module,
    train_loader,
    dev_loader,
    epochs: int = 25,
    patience: int = 4,
    lr: float = 1e-3,
):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_state = None
    best_dev_loss = float("inf")
    bad_epochs = 0
    hist_train, hist_dev = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))
        dev_loss = evaluate_loss(model, dev_loader, criterion)

        hist_train.append(train_loss)
        hist_dev.append(dev_loss)

        print(f"  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f}")

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [Early Stopping] Brak poprawy przez {patience} epoki. Zatrzymuję.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Załadowano najlepszy model (dev_loss={best_dev_loss:.4f})")

    return hist_train, hist_dev


# ---------------------------------------------------------------------------
# 8. Predykcja
# ---------------------------------------------------------------------------
def predict_proba(model: nn.Module, X_np: np.ndarray) -> np.ndarray:
    model.eval()
    X_tensor = torch.from_numpy(X_np).to(DEVICE)
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs


# ---------------------------------------------------------------------------
# 9. Zapis predykcji
# ---------------------------------------------------------------------------
def save_predictions(preds: np.ndarray, out_path: Path):
    out_path.write_text("\n".join(map(str, preds.tolist())), encoding="utf-8")
    print(f"  Zapisano predykcje ({len(preds)} wierszy): {out_path.resolve()}")


# ---------------------------------------------------------------------------
# 10. Główna funkcja
# ---------------------------------------------------------------------------
def main(args):
    print(f"\n{'='*60}")
    print("  Ball / No-Ball Text Classifier  |  Word2Vec + FFNN")
    print(f"{'='*60}\n")
    print(f"[INFO] Urządzenie: {DEVICE}")

    # --- Dane ---
    root = get_dataset_root()

    print("\n[1/6] Wczytywanie danych...")
    train_df = load_train(root / "train" / "train.tsv.gz")
    dev_in_df = load_input(root / "dev-0" / "in.tsv")
    dev_y = load_labels(root / "dev-0" / "expected.tsv")
    test_in_df = load_input(root / "test-A" / "in.tsv")

    print(f"  Train: {train_df.shape} | Dev: {dev_in_df.shape} | Test: {test_in_df.shape}")
    print(f"  Rozkład klas (train):\n{train_df['label'].value_counts(normalize=True).sort_index().to_string()}")

    # --- Tokenizacja ---
    print("\n[2/6] Tokenizacja...")
    train_tokens = train_df["text"].apply(tokenize).tolist()
    dev_tokens = dev_in_df["text"].apply(tokenize).tolist()
    test_tokens = test_in_df["text"].apply(tokenize).tolist()
    all_tokens = train_tokens + dev_tokens + test_tokens
    print(f"  Przykładowe tokeny (doc[0]): {train_tokens[0][:12]}")

    # --- Word2Vec ---
    print(f"\n[3/6] Trening Word2Vec (dim={args.w2v_dim}, epochs=20, sg=1)...")
    w2v = Word2Vec(
        sentences=all_tokens,
        vector_size=args.w2v_dim,
        window=5,
        min_count=2,
        workers=4,
        sg=1,
        negative=10,
        epochs=20,
        seed=SEED,
    )
    print(f"  Rozmiar słownika: {len(w2v.wv)}")

    # --- Wektory dokumentów ---
    print("\n[4/6] Budowanie wektorów dokumentów...")
    X_train = np.vstack([document_vector(t, w2v, args.w2v_dim) for t in train_tokens])
    X_dev = np.vstack([document_vector(t, w2v, args.w2v_dim) for t in dev_tokens])
    X_test = np.vstack([document_vector(t, w2v, args.w2v_dim) for t in test_tokens])

    y_train = train_df["label"].to_numpy(dtype=np.float32)
    y_dev = dev_y.astype(np.float32)

    # Skalowanie
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_dev_s = scaler.transform(X_dev).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)
    print(f"  X_train: {X_train_s.shape} | X_dev: {X_dev_s.shape} | X_test: {X_test_s.shape}")

    # DataLoadery
    train_loader = torch.utils.data.DataLoader(
        NumpyDataset(X_train_s, y_train), batch_size=args.batch_size, shuffle=True
    )
    dev_loader = torch.utils.data.DataLoader(
        NumpyDataset(X_dev_s, y_dev), batch_size=args.batch_size, shuffle=False
    )

    # --- Model ---
    print(f"\n[5/6] Trening FeedForwardNet (epochs={args.epochs}, patience={args.patience})...")
    model = FeedForwardNet(args.w2v_dim).to(DEVICE)
    print(f"  Architektura:\n{model}")

    train_model(
        model,
        train_loader,
        dev_loader,
        epochs=args.epochs,
        patience=args.patience,
    )

    # --- Ewaluacja dev-0 ---
    print("\n[6/6] Ewaluacja na dev-0...")
    dev_probs = predict_proba(model, X_dev_s)
    dev_pred = (dev_probs >= 0.5).astype(int)
    y_dev_int = y_dev.astype(int)

    acc = accuracy_score(y_dev_int, dev_pred)
    f1 = f1_score(y_dev_int, dev_pred)
    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  F1-score : {f1:.4f}")
    print("\n  Classification report:")
    print(classification_report(y_dev_int, dev_pred, digits=4))
    print("  Confusion matrix:")
    print(confusion_matrix(y_dev_int, dev_pred))

    # --- Predykcje test-A ---
    test_probs = predict_proba(model, X_test_s)
    test_pred = (test_probs >= 0.5).astype(int)

    out_path = Path("pred_testA_ffnn_w2v.tsv")
    save_predictions(test_pred, out_path)

    # Opcjonalnie: zapis modelu
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), models_dir / "ffnn_w2v.pt")
    w2v.save(str(models_dir / "word2vec.model"))
    print(f"  Model zapisany w: {models_dir.resolve()}")

    print(f"\n{'='*60}")
    print("  Gotowe! Predykcje w: pred_testA_ffnn_w2v.tsv")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ball/No-Ball Classifier — Word2Vec + FeedForwardNet"
    )
    parser.add_argument("--epochs", type=int, default=25, help="Liczba epok (domyślnie: 25)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (domyślnie: 4)")
    parser.add_argument("--batch-size", type=int, default=128, help="Rozmiar batcha (domyślnie: 128)")
    parser.add_argument("--w2v-dim", type=int, default=200, help="Wymiar Word2Vec (domyślnie: 200)")
    args = parser.parse_args()
    main(args)