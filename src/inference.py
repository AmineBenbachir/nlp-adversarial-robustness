"""Inference helpers used by the demo and from the command line.

Usage:
    python -m src.inference --run models/checkpoints/cnn_sst2_seed42 "a gorgeous, witty movie" "a total mess"
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from models.utils import TextClassifier

MAX_CHARS = 2000


@dataclass
class Prediction:
    """Result of a single prediction, as shown in the demo."""

    label: str
    probabilities: dict[str, float]
    inference_ms: float


@lru_cache(maxsize=8)
def load_model(run_dir: str) -> TextClassifier:
    """Load (and cache) a trained classifier from its run directory."""
    return TextClassifier.load(Path(run_dir))


def validate_text(text: str) -> str:
    """Raise ``ValueError`` with a user-facing message on invalid input; return cleaned text."""
    if text is None or not text.strip():
        raise ValueError("Please enter some text.")
    text = " ".join(text.split())
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text too long ({len(text)} characters, max {MAX_CHARS}).")
    if not any(ch.isalpha() for ch in text):
        raise ValueError("The text must contain at least one word.")
    return text


def predict(clf: TextClassifier, text: str) -> Prediction:
    """Validate ``text``, predict it and time the forward pass."""
    text = validate_text(text)
    t0 = time.perf_counter()
    probs = clf.predict_proba([text])[0]
    ms = (time.perf_counter() - t0) * 1000
    return Prediction(clf.label_names[int(probs.argmax())],
                      {name: float(p) for name, p in zip(clf.label_names, probs, strict=True)}, ms)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Predict with a trained model.")
    parser.add_argument("--run", required=True)
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()
    clf = load_model(args.run)
    for t in args.texts:
        p = predict(clf, t)
        print(f"{p.label:>10}  {max(p.probabilities.values()):.3f}  ({p.inference_ms:.1f} ms)  {t}")


if __name__ == "__main__":
    main()
