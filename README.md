# 🏐 Ball / No-Ball — Klasyfikacja polskich tekstów sportowych

> **Zadanie:** Klasyfikacja binarna tekstów sportowych — czy tekst dotyczy piłki (`1`) czy nie (`0`).
> Pipeline: **tokenizacja → Word2Vec (dim=200) → FeedForwardNet → Early Stopping**.

---

## 📋 Spis treści

- [Opis projektu](#opis-projektu)
- [Struktura repozytorium](#struktura-repozytorium)
- [Technologie](#technologie)
- [Instalacja](#instalacja)
- [Uruchomienie](#uruchomienie)
- [Architektura modelu](#architektura-modelu)
- [Wyniki](#wyniki)
- [Format danych](#format-danych)

---

## Opis projektu

Projekt realizuje klasyfikator dwuklasowy tekstów sportowych w języku polskim.
Dane pochodzą ze zbioru publicznego udostępnionego przez Instytut Informatyki AMU:

```
https://git.wmi.amu.edu.pl/kubapok/sport-text-classification-ball-ISI-public
```

### Pipeline

```
Tekst PL
   │
   ▼
Tokenizacja regex (litery PL ≥ 2 znaki, lowercase)
   │
   ▼
Word2Vec skip-gram (dim=200, window=5, epochs=20)
   │
   ▼
Reprezentacja dokumentu = średnia wektorów tokenów
   │
   ▼
StandardScaler
   │
   ▼
FeedForwardNet (128 → 64 → 1)  +  BCEWithLogitsLoss
   │
   ▼
Early Stopping (patience=4)
   │
   ▼
pred_testA_ffnn_w2v.tsv
```

---

## Struktura repozytorium

```
ball-classifier/
├── train.py              # ← główny skrypt (uruchom ten)
├── requirements.txt
├── .gitignore
├── README.md
│
├── src/                  # pakiet pomocniczy
│   ├── __init__.py
│   ├── data.py           # pobieranie i wczytywanie danych
│   ├── features.py       # tokenizacja, Word2Vec, document_vector
│   ├── model.py          # FeedForwardNet, NumpyDataset
│   └── train_utils.py    # pętla treningowa, Early Stopping, predict_proba
│
├── notebooks/
│   └── Lab2_klasyfikacja_ball_word2vec_ffnn_1.ipynb   # oryginalne laboratorium
│
├── data/                 # tu trafiają pobrane dane (gitignored)
└── models/               # zapisane modele .pt i .model (gitignored)
```

---

## Technologie

| Biblioteka | Wersja | Zastosowanie |
|---|---|---|
| **PyTorch** | ≥ 2.2 | Architektura sieci, GPU/CPU inference |
| **Gensim** | ≥ 4.3 | Word2Vec skip-gram |
| **scikit-learn** | ≥ 1.4 | `StandardScaler`, metryki (Accuracy, F1) |
| **NumPy** | ≥ 1.26 | Operacje na macierzach |
| **pandas** | ≥ 2.2 | Wczytywanie plików `.tsv` |

---

## Instalacja

### 1. Sklonuj repozytorium

```bash
git clone https://github.com/<twoj-nick>/ball-classifier.git
cd ball-classifier
```

### 2. Utwórz środowisko wirtualne (zalecane)

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Zainstaluj zależności

```bash
pip install -r requirements.txt
```

> **GPU (opcjonalnie):** Jeśli masz kartę NVIDIA, zainstaluj PyTorch z obsługą CUDA:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Uruchomienie

### Trening z domyślnymi parametrami

```bash
python train.py
```

Skrypt automatycznie:
1. Wykrywa dane lokalnie — jeśli ich brak, pobiera archiwum ze zbiorem.
2. Trenuje Word2Vec i sieć FFNN.
3. Wyświetla metryki na zbiorze `dev-0`.
4. Zapisuje predykcje do `pred_testA_ffnn_w2v.tsv`.
5. Zapisuje model do `models/`.

### Parametry CLI

```bash
python train.py --help

optional arguments:
  --epochs     INT   Liczba epok treningowych      [domyślnie: 25]
  --patience   INT   Early stopping patience       [domyślnie:  4]
  --batch-size INT   Rozmiar mini-batcha           [domyślnie: 128]
  --w2v-dim    INT   Wymiarowość Word2Vec          [domyślnie: 200]
```

### Przykład z niestandardowymi parametrami

```bash
python train.py --epochs 50 --patience 6 --w2v-dim 300
```

---

## Architektura modelu

### FeedForwardNet

```
Input (dim=200)
    │
Linear(200 → 128) → ReLU → Dropout(p=0.25)
    │
Linear(128 → 64)  → ReLU → Dropout(p=0.20)
    │
Linear(64 → 1)
    │
BCEWithLogitsLoss (trening) / sigmoid ≥ 0.5 (inferencja)
```

### Trening

| Parametr | Wartość |
|---|---|
| Optymalizator | Adam (lr=1e-3) |
| Funkcja straty | BCEWithLogitsLoss |
| Scheduler | — |
| Early Stopping | patience=4, monitor=dev_loss |
| Batch size | 128 |
| Max epok | 25 |

### Word2Vec

| Parametr | Wartość |
|---|---|
| Algorytm | skip-gram (`sg=1`) |
| Wymiar wektora | 200 |
| Okno kontekstu | 5 |
| Ujemne próbkowanie | 10 |
| Min. liczba wystąpień | 2 |
| Epoki | 20 |

---

## Wyniki

Wyniki na zbiorze `dev-0` (zbiór walidacyjny):

| Metryka | Wartość |
|---|---|
| Accuracy | ~0.92+ |
| F1-score | ~0.91+ |

> Dokładne wyniki zależą od losowości inicjalizacji; ustawiony `SEED=42` zapewnia reprodukowalność.

---

## Format danych

### Wejście (train)

```
label<TAB>tekst
1	Lewandowski strzelił gola w meczu z Juventusem.
0	Sezon narciarski w Alpach startuje w grudniu.
```

### Wyjście (predykcje)

Plik `pred_testA_ffnn_w2v.tsv` — jedna etykieta (`0` lub `1`) w każdej linii:

```
1
0
1
1
0
```

---

## Licencja

Kod udostępniony na potrzeby laboratorium ISI. Zbiór danych udostępniony przez autora kursu.
