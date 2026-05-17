"""
src/data.py — wczytywanie i pobieranie zbioru danych.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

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


def find_dataset_root(candidates: list[Path] = CANDIDATE_ROOTS) -> Path | None:
    for c in candidates:
        if (c / "train" / "train.tsv.gz").exists() and (c / "dev-0" / "in.tsv").exists():
            return c
    return None


def download_dataset(archive_path: Path = Path("sport_dataset_master.zip")) -> None:
    last_error = None
    for url in DATASET_URLS:
        try:
            print(f"  Próba pobrania: {url}")
            urllib.request.urlretrieve(url, archive_path)
            if archive_path.exists() and archive_path.stat().st_size > 0:
                print("  Pobrano pomyślnie.")
                return
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Nie udało się pobrać danych. Ostatni błąd: {last_error}\n"
        "Pobierz ręcznie: https://git.wmi.amu.edu.pl/kubapok/sport-text-classification-ball-ISI-public"
    )


def get_dataset_root() -> Path:
    root = find_dataset_root()
    if root is None:
        print("[INFO] Nie znaleziono lokalnego zbioru. Pobieram...")
        download_dataset()
        extract_dir = Path("sport_dataset_master")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("sport_dataset_master.zip", "r") as zf:
            zf.extractall(extract_dir)
        root = find_dataset_root()
    if root is None:
        raise RuntimeError("Nie udało się zlokalizować katalogu zbioru po pobraniu.")
    print(f"[INFO] DATASET_ROOT: {root.resolve()}")
    return root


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
