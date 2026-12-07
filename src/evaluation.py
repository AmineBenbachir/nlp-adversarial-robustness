"""Metrics, statistical tests and the attack-evaluation entry point.

Usage (after training):
    python -m src.evaluation --run models/checkpoints/cnn_sst2_seed42 --attacks char synonym --n 500
    python -m src.evaluation --run models/checkpoints/distilbert_sst2_seed42 --attacks ta_textfooler --n 500

Writes ``<run>/eval/<attack>.csv`` (one row per attacked example, used for error analysis)
and ``<run>/eval/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.attacks import AttackResult, get_attack
from src.config import load_config
from src.preprocessing import load_split

if TYPE_CHECKING:
    from models.utils import TextClassifier


# ---------------------------------------------------------------------------- basic metrics
def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Accuracy, macro-F1 and confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ---------------------------------------------------------------------------- statistics
def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``values`` with a percentile bootstrap confidence interval."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """McNemar test for two classifiers evaluated on the same examples.

    ``b`` = A right / B wrong, ``c`` = A wrong / B right. Exact binomial test when
    ``b + c < 25``, otherwise chi-square with continuity correction.
    """
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "test": "none"}
    if b + c < 25:
        p = stats.binomtest(b, b + c, 0.5).pvalue
        return {"b": b, "c": c, "statistic": float(b), "p_value": float(p), "test": "exact"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1)), "test": "chi2"}


def seed_summary(values: Sequence[float]) -> dict:
    """Mean, std and 95% t-interval over runs with different seeds."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if v.size < 2:
        return {"mean": mean, "std": 0.0, "ci_low": mean, "ci_high": mean, "n": int(v.size)}
    sem = v.std(ddof=1) / np.sqrt(v.size)
    half = stats.t.ppf(0.975, v.size - 1) * sem
    return {"mean": mean, "std": float(v.std(ddof=1)), "ci_low": mean - half, "ci_high": mean + half, "n": int(v.size)}


# ---------------------------------------------------------------------------- attack metrics
def robust_indicator(results: list[AttackResult]) -> np.ndarray:
    """1 if the example is still correctly classified after the attack, else 0."""
    return np.array([r.status == "failed" for r in results], dtype=float)


def attack_metrics(results: list[AttackResult]) -> dict:
    """Standard robustness metrics (Morris et al., 2020 conventions)."""
    n = len(results)
    succ = [r for r in results if r.status == "success"]
    fail = [r for r in results if r.status == "failed"]
    attacked = len(succ) + len(fail)  # originally correct
    adv_acc, lo, hi = bootstrap_ci(robust_indicator(results))
    return {
        "n_examples": n,
        "clean_accuracy": attacked / max(n, 1),
        "adversarial_accuracy": adv_acc,
        "adversarial_accuracy_ci95": [lo, hi],
        "attack_success_rate": len(succ) / max(attacked, 1),
        "avg_perturbation_rate": float(np.mean([r.perturbation_rate for r in succ])) if succ else 0.0,
        "avg_changed_words": float(np.mean([r.num_changed_words for r in succ])) if succ else 0.0,
        "avg_queries": float(np.mean([r.num_queries for r in results if r.status != "skipped"] or [0])),
    }


def semantic_similarity(results: list[AttackResult],
                        model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> float | None:
    """Mean cosine similarity between original and adversarial texts (successful attacks only).

    Optional: needs ``sentence-transformers``; returns None if unavailable.
    """
    succ = [r for r in results if r.status == "success"]
    if not succ:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(model_name)
    a = model.encode([r.original_text for r in succ], normalize_embeddings=True)
    b = model.encode([r.perturbed_text for r in succ], normalize_embeddings=True)
    return float(np.mean(np.sum(a * b, axis=1)))


def transfer_rate(attack_csv: str | Path, target: TextClassifier) -> dict:
    """Do adversarial examples found against one model also fool ``target``?

    Uses the successful attacks of a source run (``eval/<attack>_r<budget>.csv``). Among those
    whose *original* text the target classifies correctly, the transfer rate is the share whose
    adversarial text the target misclassifies (Papernot et al., 2016 style transferability).
    """
    df = pd.read_csv(attack_csv, keep_default_na=False)
    succ = df[df["status"] == "success"]
    if succ.empty:
        return {"n_source_adversarial": 0, "n_evaluated": 0, "transfer_rate": float("nan")}
    labels = succ["label"].to_numpy()
    orig_ok = target.predict(succ["original_text"].tolist()) == labels
    fooled = target.predict(succ["perturbed_text"].tolist()) != labels
    n = int(orig_ok.sum())
    return {"n_source_adversarial": len(succ), "n_evaluated": n,
            "transfer_rate": float((orig_ok & fooled).sum() / n) if n else float("nan")}


# ---------------------------------------------------------------------------- entry point
def evaluate_run(run_dir: str | Path, attacks: list[str], n: int = 500, seed: int = 0,
                 max_perturb_ratio: float = 0.2, with_similarity: bool = False) -> dict:
    """Attack ``n`` test examples of a trained run with each attack and save everything."""
    from models.utils import TextClassifier  # local import keeps metrics importable without torch models

    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    clf = TextClassifier.load(run_dir)
    test = load_split(cfg["data"]["dataset"], "test").subset(n, seed=seed)
    out_dir = run_dir / "eval"
    out_dir.mkdir(exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for name in attacks:
        kwargs = {"seed": seed, "max_perturb_ratio": max_perturb_ratio}
        if name == "backtranslation":
            kwargs["device"] = str(clf.device)
        attack = get_attack(name, **kwargs)
        t0 = time.time()
        results = attack.run(clf, test.texts, test.labels)
        metrics = attack_metrics(results)
        metrics["seconds"] = round(time.time() - t0, 1)
        metrics["max_perturb_ratio"] = max_perturb_ratio
        if with_similarity:
            metrics["semantic_similarity"] = semantic_similarity(results)
        key = f"{name}@{max_perturb_ratio}"
        summary[key] = metrics
        df = pd.DataFrame([r.to_dict() for r in results])
        df["error_category"] = ""  # filled by hand / notebooks/analysis.ipynb for the error analysis
        df.to_csv(out_dir / f"{name}_r{max_perturb_ratio}.csv", index=False)
        print(f"[{run_dir.name}] {key}: clean={metrics['clean_accuracy']:.3f} "
              f"adv={metrics['adversarial_accuracy']:.3f} ASR={metrics['attack_success_rate']:.3f} "
              f"pert={metrics['avg_perturbation_rate']:.3f} ({metrics['seconds']}s)")
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Attack a trained model and compute robustness metrics.")
    parser.add_argument("--run", required=True, help="run directory in models/checkpoints/")
    parser.add_argument("--attacks", nargs="+", default=["char", "synonym"],
                        help="char, synonym, backtranslation, ta_textfooler, ta_deepwordbug, ta_pwws, ta_bae")
    parser.add_argument("--n", type=int, default=500, help="number of test examples to attack")
    parser.add_argument("--max-perturb-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--similarity", action="store_true", help="also compute semantic similarity (SBERT)")
    args = parser.parse_args()
    evaluate_run(args.run, args.attacks, args.n, args.seed, args.max_perturb_ratio, args.similarity)


if __name__ == "__main__":
    main()
