"""Download SST-2 / AG News from the Hugging Face Hub and write train/dev/test CSVs.

Usage:
    python data/scripts/download_data.py --dataset sst2
    python data/scripts/download_data.py --dataset ag_news

Split policy (fixed seed, documented in the report):
- SST-2: the official test set has no labels, so the official validation set (872 ex.)
  becomes our test set, and 5% of the official train set (stratified) becomes our dev set.
- AG News: official test set kept; 5% of train (stratified) becomes dev.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "sst2": ("stanfordnlp/sst2", "sentence", "validation"),
    "ag_news": ("fancyzhx/ag_news", "text", "test"),
}


def main() -> None:
    """Download the dataset and write the processed splits."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=SOURCES, default="sst2")
    parser.add_argument("--dev-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset  # imported here: only needed for download

    hub_name, text_col, test_split = SOURCES[args.dataset]
    ds = load_dataset(hub_name)
    raw_dir = ROOT / "data" / "raw" / args.dataset
    out_dir = ROOT / "data" / "processed" / args.dataset
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def to_df(split: str) -> pd.DataFrame:
        """Save the raw split and return it as a (text, label) frame."""
        df = ds[split].to_pandas()
        df.to_csv(raw_dir / f"{split}.csv", index=False)
        return pd.DataFrame({"text": df[text_col].astype(str).str.strip(), "label": df["label"].astype(int)})

    train_full = to_df("train")
    test = to_df(test_split)
    train, dev = train_test_split(
        train_full, test_size=args.dev_size, random_state=args.seed, stratify=train_full["label"]
    )
    for name, df in {"train": train, "dev": dev, "test": test}.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        dist = df["label"].value_counts(normalize=True).round(3).to_dict()
        print(f"{args.dataset}/{name}: {len(df):>7} rows | label dist {dist}")


if __name__ == "__main__":
    main()
