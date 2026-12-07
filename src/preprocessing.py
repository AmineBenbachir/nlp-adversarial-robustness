"""Text preprocessing, vocabulary and dataset loading.

The processed datasets live in ``data/processed/<dataset>/{train,dev,test}.csv`` with two
columns: ``text`` and ``label``. They are produced by ``data/scripts/download_data.py``.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")

# Can be redirected (tests, Colab with Drive) with the NLP_DATA_DIR environment variable.
DATA_DIR = Path(os.environ.get("NLP_DATA_DIR", Path(__file__).resolve().parents[1] / "data" / "processed"))

LABEL_NAMES: dict[str, list[str]] = {
    "sst2": ["negative", "positive"],
    "ag_news": ["World", "Sports", "Business", "Sci/Tech"],
}


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    """Simple regex tokenizer used by the CNN/LSTM baselines.

    Words (keeping clitics such as ``n't`` or ``'s`` attached) and single punctuation
    characters become separate tokens.
    """
    return _TOKEN_RE.findall(normalize(text))


@dataclass
class Vocab:
    """Word-level vocabulary for the non-transformer models."""

    itos: list[str]

    def __post_init__(self) -> None:
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @property
    def pad_id(self) -> int:
        """Index of the padding token."""
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        """Index of the unknown-word token."""
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 1, max_size: int | None = None) -> Vocab:
        """Build a vocabulary from training texts (most frequent tokens first)."""
        counts = Counter(tok for text in texts for tok in tokenize(text))
        tokens = [t for t, c in counts.most_common() if c >= min_freq]
        if max_size is not None:
            tokens = tokens[: max_size - 2]
        return cls([PAD_TOKEN, UNK_TOKEN] + tokens)

    def encode(self, text: str, max_len: int) -> list[int]:
        """Map a text to token ids, truncated to ``max_len`` (no padding)."""
        ids = [self.stoi.get(tok, self.unk_id) for tok in tokenize(text)][:max_len]
        return ids or [self.unk_id]  # never return an empty sequence

    def save(self, path: str | Path) -> None:
        """Write the vocabulary (list of tokens) as JSON."""
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        """Read a vocabulary written by :meth:`save`."""
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Split:
    """A dataset split held in memory."""

    texts: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.texts)

    def subset(self, n: int | None, seed: int = 0) -> Split:
        """Deterministic random subset of size ``n`` (whole split if ``n`` is None)."""
        if n is None or n >= len(self):
            return self
        df = pd.DataFrame({"text": self.texts, "label": self.labels}).sample(n=n, random_state=seed)
        return Split(df["text"].tolist(), df["label"].tolist())


def load_split(dataset: str, split: str, data_dir: str | Path = DATA_DIR) -> Split:
    """Load one processed split from CSV."""
    path = Path(data_dir) / dataset / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python data/scripts/download_data.py --dataset {dataset}"
        )
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df["text"].str.strip().astype(bool)]  # drop empty texts
    return Split(df["text"].astype(str).tolist(), df["label"].astype(int).tolist())


def load_dataset(dataset: str, data_dir: str | Path = DATA_DIR) -> dict[str, Split]:
    """Load train/dev/test splits."""
    return {s: load_split(dataset, s, data_dir) for s in ("train", "dev", "test")}


def dataset_stats(splits: dict[str, Split]) -> pd.DataFrame:
    """Size, class distribution and length statistics per split (for README / report)."""
    rows = []
    for name, sp in splits.items():
        lengths = [len(t.split()) for t in sp.texts]
        dist = pd.Series(sp.labels).value_counts(normalize=True).sort_index()
        rows.append({
            "split": name,
            "size": len(sp),
            "mean_len": round(sum(lengths) / max(len(lengths), 1), 1),
            "max_len": max(lengths, default=0),
            **{f"class_{k}": round(v, 3) for k, v in dist.items()},
        })
    return pd.DataFrame(rows)
