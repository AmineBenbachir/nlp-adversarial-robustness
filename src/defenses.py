"""Defenses: training-set augmentation and adversarial training.

- ``augment_split``: model-agnostic augmentation with random perturbations (typos, synonyms,
  back-translation). Cheap; no model in the loop.
- ``adversarial_examples``: attack the trained model on a subset of the *training* set and
  return the successful adversarial texts with their *true* labels. Retraining on
  train + these examples is the adversarial-training defense (Goodfellow et al., 2015;
  Morris et al., 2020 for the text version).
"""

from __future__ import annotations

import random

from src.attacks import (
    BackTranslator,
    CharAttack,
    Classifier,
    get_attack,
    is_attackable,
    pos_tags,
    wordnet_synonyms,
)
from src.preprocessing import Split


def perturb_text(text: str, method: str, p: float, rng: random.Random) -> str:
    """Randomly perturb a fraction ``p`` of the attackable words (at least one)."""
    words = text.split()
    idx = [i for i, w in enumerate(words) if is_attackable(w)]
    if not idx:
        return text
    k = max(1, round(p * len(words)))
    char_attack = CharAttack(max_candidates=5)
    tags = pos_tags(words) if method == "synonym" else [None] * len(words)
    for i in rng.sample(idx, min(k, len(idx))):
        if method == "char":
            cands = char_attack.candidates(words[i], rng)
        elif method == "synonym":
            cands = list(wordnet_synonyms(words[i], tags[i]))
        else:
            raise ValueError(method)
        if cands:
            words[i] = rng.choice(cands)
    return " ".join(words)


def augment_split(split: Split, method: str = "char", n_aug: int = 1, p: float = 0.15,
                  max_examples: int | None = None, seed: int = 0, device: str = "cpu") -> Split:
    """Return ``split`` plus ``n_aug`` perturbed copies of (a subset of) its examples.

    ``method`` is ``char``, ``synonym``, ``mixed`` (half char, half synonym) or
    ``backtranslation``.
    """
    rng = random.Random(seed)
    src = split.subset(max_examples, seed=seed)
    new_texts, new_labels = list(split.texts), list(split.labels)
    if method == "backtranslation":
        bt = BackTranslator("fr", device=device, num_return=n_aug)
        for i in range(0, len(src), 32):
            paras = bt.paraphrases(src.texts[i:i + 32], n=n_aug)
            for ps, y in zip(paras, src.labels[i:i + 32], strict=True):
                new_texts += ps
                new_labels += [y] * len(ps)
        return Split(new_texts, new_labels)
    for _ in range(n_aug):
        for t, y in zip(src.texts, src.labels, strict=True):
            m = rng.choice(("char", "synonym")) if method == "mixed" else method
            new_texts.append(perturb_text(t, m, p, rng))
            new_labels.append(y)
    return Split(new_texts, new_labels)


def adversarial_examples(clf: Classifier, split: Split, attack_name: str = "char", n: int = 2000,
                         seed: int = 0, **attack_kwargs: float) -> Split:
    """Successful adversarial examples on ``n`` training examples, labelled with the true label."""
    attack = get_attack(attack_name, seed=seed, **attack_kwargs)
    sub = split.subset(n, seed=seed)
    results = attack.run(clf, sub.texts, sub.labels)
    ok = [r for r in results if r.status == "success"]
    return Split([r.perturbed_text for r in ok], [r.label for r in ok])
