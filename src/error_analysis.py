"""Helpers for the error analysis (report section, >= 100 categorised errors).

Two kinds of errors are analysed:
1. **Clean errors**: test examples misclassified without any attack
   (``<run>/test_predictions.csv``).
2. **Adversarial errors**: successful attacks (``<run>/eval/<attack>_r<budget>.csv``).

The functions below give an automatic *pre*-categorisation from linguistic cues
(negation, contrast, part of speech of the changed word...). The intended workflow is:
pre-categorise automatically -> check/correct ~100+ rows by hand in the CSV
(``error_category`` column) -> report counts and examples.
"""

from __future__ import annotations

import re

import pandas as pd

from src.attacks import pos_tags

NEGATIONS = {"not", "no", "never", "n't", "nothing", "nobody", "none", "neither", "nor", "without", "hardly"}
CONTRASTS = {"but", "however", "although", "though", "despite", "yet", "while", "whereas", "nevertheless"}
INTENSIFIERS = {"very", "too", "so", "really", "extremely", "quite", "rather", "pretty", "most", "least"}

# Suggested taxonomy for the manual pass (keep it short and mutually exclusive)
CLEAN_TAXONOMY = ["negation", "contrast/mixed sentiment", "sarcasm/irony", "missing world knowledge",
                  "rare/unknown words", "label noise", "other"]
ADV_TAXONOMY = ["typo on sentiment word", "synonym keeps meaning (true robustness failure)",
                "synonym changes meaning (invalid adversarial example)", "function/neutral word changed",
                "paraphrase", "other"]


def text_flags(text: str) -> dict:
    """Linguistic cues present in a text."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    return {
        "has_negation": bool(words & NEGATIONS),
        "has_contrast": bool(words & CONTRASTS),
        "has_intensifier": bool(words & INTENSIFIERS),
        "n_words": len(text.split()),
    }


def categorize_clean_errors(pred_csv: str) -> pd.DataFrame:
    """Misclassified test examples with automatic cues and a suggested category."""
    df = pd.read_csv(pred_csv, keep_default_na=False)
    err = df[df["label"] != df["pred"]].copy()
    if err.empty:
        return err
    flags = err["text"].apply(text_flags).apply(pd.Series)
    err = pd.concat([err, flags], axis=1)
    err["suggested_category"] = [
        "negation" if r.has_negation else "contrast/mixed sentiment" if r.has_contrast else "other"
        for r in err.itertuples()
    ]
    err["confidence_bucket"] = pd.cut(err["confidence"], [0, 0.6, 0.8, 0.95, 1.0],
                                      labels=["<0.6", "0.6-0.8", "0.8-0.95", ">0.95"])
    return err


def _changed_word_pos(row: pd.Series) -> str:
    """Coarse POS of the first changed word, tagged in the original sentence context."""
    if row["changes"] == "" or "->" not in str(row["changes"]):
        return "none"
    first_old = str(row["changes"]).split(";")[0].split("->")[0].strip()
    words = str(row["original_text"]).split()
    if first_old not in words:
        return "paraphrase"
    tag = pos_tags(words)[words.index(first_old)] or ""
    return {"J": "adjective", "R": "adverb", "V": "verb", "N": "noun"}.get(tag[:1], "other")


def categorize_attacks(attack_csv: str) -> pd.DataFrame:
    """Successful attacks with automatic cues (POS of changed word, #changes, flags)."""
    df = pd.read_csv(attack_csv, keep_default_na=False)
    succ = df[df["status"] == "success"].copy()
    if succ.empty:
        return succ
    succ["changed_pos"] = succ.apply(_changed_word_pos, axis=1)
    succ["n_changes_bucket"] = pd.cut(succ["num_changed_words"], [0, 1, 2, 100], labels=["1", "2", "3+"])
    flags = succ["original_text"].apply(text_flags).apply(pd.Series)
    succ = pd.concat([succ, flags], axis=1)
    succ["confidence_drop"] = succ["original_conf"] - succ["perturbed_conf"]
    return succ


def breakdown(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Counts and percentages of a categorical column (for the quantitative table)."""
    c = df[col].value_counts()
    return pd.DataFrame({"count": c, "percent": (100 * c / c.sum()).round(1)})
