"""Adversarial attacks at three granularities, all black-box (they only call ``predict_proba``).

Implemented from scratch:
- ``CharAttack``  (character level, DeepWordBug-style): typos on the most important words.
- ``SynonymAttack`` (word level, PWWS/TextFooler-style): WordNet synonym substitution.
- ``BackTranslationAttack`` (sentence level): paraphrases via round-trip machine translation.

Both word/char attacks use the same greedy search:
1. rank words by importance = drop in true-class probability when the word is deleted;
2. walk words in that order, try candidate replacements, keep the one that lowers the
   true-class probability most; stop as soon as the prediction flips or the budget
   (``max_perturb_ratio`` of the words) is spent.

``TextAttackAttack`` additionally wraps published TextAttack recipes (TextFooler,
DeepWordBug, PWWS, BAE) so results can be compared with the literature.
"""

from __future__ import annotations

import difflib
import math
import random
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from tqdm.auto import tqdm

STOPWORDS = frozenset("""
a an the and or but if then so of to in on at by for with from as into about over after before
is are was were be been being am do does did has have had i me my we our you your he him his she
her it its they them their this that these those there here what which who whom whose when where
why how all any both each few more most other some such only own same than too very s t can will
just should now also up down out off again further once
""".split())
# Negations and intensifiers are deliberately NOT stopwords: changing them changes meaning,
# and we want attacks to preserve meaning.

class Classifier(Protocol):
    """What an attack needs from a model: probabilities and a query counter."""

    n_queries: int

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Class probabilities, shape ``(len(texts), num_classes)``."""
        ...


_KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_ROW_OFFSETS = [0.0, 0.25, 0.75]  # physical stagger of QWERTY rows, in key widths


def _keyboard_neighbors() -> dict[str, str]:
    """Physically adjacent keys on a QWERTY keyboard (e.g. 'a' -> 'qwsz')."""
    pos = {ch: (r, c + _ROW_OFFSETS[r]) for r, row in enumerate(_KEYBOARD_ROWS) for c, ch in enumerate(row)}
    neigh: dict[str, str] = {}
    for ch, (r, x) in pos.items():
        same_row = [o for o, (r2, x2) in pos.items() if r2 == r and abs(x2 - x) == 1.0]
        other_rows = [o for o, (r2, x2) in pos.items() if abs(r2 - r) == 1 and abs(x2 - x) <= 1.0]
        neigh[ch] = "".join(sorted(same_row + other_rows))
    return neigh


KEYBOARD_NEIGHBORS = _keyboard_neighbors()


@dataclass
class AttackResult:
    """Outcome of attacking one example."""

    original_text: str
    perturbed_text: str
    label: int
    original_pred: int
    perturbed_pred: int
    status: str  # "skipped" (already misclassified), "success" or "failed"
    num_queries: int
    num_words: int
    num_changed_words: int
    original_conf: float  # probability of the true label before the attack
    perturbed_conf: float  # ... and after
    changes: list[tuple[int, str, str]] = field(default_factory=list)  # (position, old, new)
    attack_name: str = ""

    @property
    def perturbation_rate(self) -> float:
        """Fraction of the words that were changed."""
        return self.num_changed_words / max(self.num_words, 1)

    def to_dict(self) -> dict:
        """Flat dictionary (one CSV row), changes rendered as ``old->new; ...``."""
        d = asdict(self)
        d["perturbation_rate"] = self.perturbation_rate
        d["changes"] = "; ".join(f"{o}->{n}" for _, o, n in self.changes)
        return d


def word_change_count(a: str, b: str) -> int:
    """Number of words of ``a`` not kept in ``b`` (difflib alignment), for sentence-level edits."""
    wa, wb = a.split(), b.split()
    kept = sum(block.size for block in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_matching_blocks())
    return len(wa) - kept


def is_attackable(word: str) -> bool:
    """Only alphabetic, non-stopword tokens of 2+ letters are perturbed."""
    return word.isalpha() and len(word) > 1 and word.lower() not in STOPWORDS


class Attack(ABC):
    """Base class: ``attack(clf, text, label)`` on one example, ``run`` on a dataset."""

    name = "attack"
    level = "word"

    def __init__(self, max_perturb_ratio: float = 0.2, seed: int = 0) -> None:
        self.max_perturb_ratio = max_perturb_ratio
        self.seed = seed

    @abstractmethod
    def attack(self, clf: Classifier, text: str, label: int) -> AttackResult:
        """Attack one example whose true class is ``label``."""

    def run(self, clf: Classifier, texts: list[str], labels: list[int], progress: bool = True) -> list[AttackResult]:
        """Attack every example of a dataset (same order as the inputs)."""
        it = zip(texts, labels, strict=True)
        if progress:
            it = tqdm(list(it), desc=f"{self.name}", leave=False)
        return [self.attack(clf, t, int(y)) for t, y in it]

    def _skipped(self, text: str, label: int, pred: int, conf: float, n_words: int) -> AttackResult:
        """Result for an example the model already gets wrong (nothing to attack)."""
        return AttackResult(text, text, label, pred, pred, "skipped", 1, n_words, 0, conf, conf,
                            attack_name=self.name)


class GreedyWordAttack(Attack):
    """Greedy importance-ranked substitution; subclasses only define ``candidates``."""

    def __init__(self, max_perturb_ratio: float = 0.2, max_candidates: int = 15, seed: int = 0) -> None:
        super().__init__(max_perturb_ratio, seed)
        self.max_candidates = max_candidates

    @abstractmethod
    def candidates(self, word: str, rng: random.Random, pos: str | None = None) -> list[str]:
        """Replacement candidates for ``word`` (must not include ``word`` itself)."""

    def context(self, words: list[str]) -> list[str | None]:
        """Per-word context passed to ``candidates`` (POS tags for the synonym attack)."""
        return [None] * len(words)

    def attack(self, clf: Classifier, text: str, label: int) -> AttackResult:
        """Greedy importance-ranked search (see module docstring)."""
        rng = random.Random(f"{self.seed}-{text}")  # deterministic per example
        q0 = clf.n_queries
        words = text.split()
        probs = clf.predict_proba([text])[0]
        pred, conf0 = int(probs.argmax()), float(probs[label])
        if pred != label:
            return self._skipped(text, label, pred, conf0, len(words))

        positions = [i for i, w in enumerate(words) if is_attackable(w)]
        current, cur_conf, cur_pred, changes = list(words), conf0, pred, []
        if positions:
            # 1) importance ranking by deletion
            variants = [" ".join(words[:i] + words[i + 1:]) for i in positions]
            drop = conf0 - clf.predict_proba(variants)[:, label]
            order = [positions[j] for j in np.argsort(-drop)]
            budget = max(1, math.ceil(self.max_perturb_ratio * len(words)))
            ctx = self.context(words)

            # 2) greedy substitution
            for i in order:
                if len(changes) >= budget:
                    break
                cands = self.candidates(words[i], rng, ctx[i])[: self.max_candidates]
                if not cands:
                    continue
                trials = [" ".join(current[:i] + [c] + current[i + 1:]) for c in cands]
                tp = clf.predict_proba(trials)
                true_p = tp[:, label]
                best = int(true_p.argmin())
                if true_p[best] < cur_conf:
                    changes.append((i, words[i], cands[best]))
                    current[i] = cands[best]
                    cur_conf, cur_pred = float(true_p[best]), int(tp[best].argmax())
                    if cur_pred != label:
                        break

        status = "success" if cur_pred != label else "failed"
        return AttackResult(text, " ".join(current), label, pred, cur_pred, status, clf.n_queries - q0,
                            len(words), len(changes), conf0, cur_conf, changes, self.name)


class CharAttack(GreedyWordAttack):
    """Character-level typos: adjacent swap, deletion, insertion, keyboard-neighbour substitution."""

    name, level = "char", "char"

    def candidates(self, word: str, rng: random.Random, pos: str | None = None) -> list[str]:
        """Up to ``max_candidates`` distinct typos of ``word`` (``pos`` is unused)."""
        w, out = word, set()
        letters = "abcdefghijklmnopqrstuvwxyz"
        for _ in range(self.max_candidates * 3):
            op = rng.choice(("swap", "delete", "insert", "substitute"))
            if len(w) < 3 and op in ("swap", "delete"):
                op = "substitute"
            if op == "swap":
                j = rng.randrange(len(w) - 1)
                new = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            elif op == "delete":
                j = rng.randrange(len(w))
                new = w[:j] + w[j + 1:]
            elif op == "insert":
                j = rng.randrange(len(w) + 1)
                new = w[:j] + rng.choice(letters) + w[j:]
            else:
                j = rng.randrange(len(w))
                pool = KEYBOARD_NEIGHBORS.get(w[j].lower(), letters)
                new = w[:j] + rng.choice(pool) + w[j + 1:]
            if new and new != w:
                out.add(new)
            if len(out) >= self.max_candidates:
                break
        return sorted(out)  # sorted for determinism


_PENN_TO_WN = {"J": "a", "V": "v", "N": "n", "R": "r"}


def pos_tags(words: list[str]) -> list[str | None]:
    """Penn Treebank tag of each word in context (NLTK perceptron tagger).

    Returns ``None`` tags if the tagger data is missing (``nltk.download('averaged_perceptron_tagger_eng')``).
    """
    import nltk

    try:
        return [t for _, t in nltk.pos_tag(words)]
    except LookupError:
        return [None] * len(words)


def _inflect(lemma: str, penn_tag: str | None) -> str:
    """Inflect a WordNet base form to match the original word's tag ("travel" + VBZ -> "travels")."""
    if not penn_tag or penn_tag[:1] not in _PENN_TO_WN or penn_tag in ("NN", "VB", "JJ", "RB"):
        return lemma
    if penn_tag in ("NNS", "VBZ") and lemma.endswith("s"):  # already inflected-looking ("works")
        return lemma
    try:
        from lemminflect import getInflection
    except ImportError:
        return lemma
    forms = getInflection(lemma, tag=penn_tag)
    return forms[0] if forms else lemma


@lru_cache(maxsize=50_000)
def wordnet_synonyms(word: str, penn_tag: str | None = None, max_senses: int = 2) -> tuple[str, ...]:
    """Meaning-preserving WordNet synonyms of ``word``, inflected like the original.

    Constraints (PWWS-style): same part of speech as the word *in context*, only the
    ``max_senses`` most frequent senses, single words, inflection matched with lemminflect.
    Without them, substitutions such as "great" -> "bully" or "moves" -> "travel" appear.
    If ``penn_tag`` is None, the word's dominant POS (WordNet lemma frequency) is used.
    """
    from nltk.corpus import wordnet as wn

    w = word.lower()
    synsets = wn.synsets(w)
    if not synsets:
        return ()
    if penn_tag and penn_tag[:1] not in _PENN_TO_WN:
        return ()  # determiners, conjunctions, pronouns...: never substituted
    pos = _PENN_TO_WN.get(penn_tag[:1]) if penn_tag else None
    if pos is None:
        freq: dict[str, int] = {}
        for syn in synsets:
            p = "a" if syn.pos() == "s" else syn.pos()
            freq[p] = freq.get(p, 0) + sum(lem.count() + 1 for lem in syn.lemmas() if lem.name().lower() == w)
        pos = max(freq, key=freq.get)
    synsets = [syn for syn in synsets if ("a" if syn.pos() == "s" else syn.pos()) == pos][:max_senses]
    syns: list[str] = []
    for synset in synsets:
        for lemma in synset.lemmas():
            name = _inflect(lemma.name().lower(), penn_tag)
            if name.isalpha() and name != w and name not in syns:
                syns.append(name)
    return tuple(syns)


class SynonymAttack(GreedyWordAttack):
    """Word-level synonym substitution with WordNet, POS-constrained (PWWS-style).

    Needs ``nltk.download('wordnet')`` and ``nltk.download('averaged_perceptron_tagger_eng')``.
    """

    name, level = "synonym", "word"

    def context(self, words: list[str]) -> list[str | None]:
        """Penn POS tags of the sentence, so synonyms match the word's role in context."""
        return pos_tags(words)

    def candidates(self, word: str, rng: random.Random, pos: str | None = None) -> list[str]:
        """POS-constrained, inflected WordNet synonyms of ``word``."""
        return list(wordnet_synonyms(word, pos))


class BackTranslator:
    """Round-trip translation (en -> pivot -> en) with MarianMT, used for paraphrasing.

    Models are downloaded from the Hugging Face Hub the first time (~300 MB per direction).
    """

    def __init__(self, pivot: str = "fr", device: str = "cpu", num_return: int = 5) -> None:
        from transformers import MarianMTModel, MarianTokenizer

        self.device, self.num_return = device, num_return
        fwd, bwd = f"Helsinki-NLP/opus-mt-en-{pivot}", f"Helsinki-NLP/opus-mt-{pivot}-en"
        self.tok_f, self.tok_b = MarianTokenizer.from_pretrained(fwd), MarianTokenizer.from_pretrained(bwd)
        self.m_f = MarianMTModel.from_pretrained(fwd).to(device).eval()
        self.m_b = MarianMTModel.from_pretrained(bwd).to(device).eval()

    def _translate(self, texts: list[str], tok: Any, model: Any, n: int, sample: bool) -> list[str]:
        """Translate ``texts`` with ``n`` outputs each (sampling or beam search)."""
        import torch

        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            out = model.generate(**enc, num_return_sequences=n, do_sample=sample, top_p=0.9,
                                 num_beams=1 if sample else n, max_new_tokens=256)
        return tok.batch_decode(out, skip_special_tokens=True)

    def paraphrases(self, texts: list[str], n: int | None = None) -> list[list[str]]:
        """``n`` paraphrases per input text (sampling in the backward direction for diversity)."""
        n = n or self.num_return
        pivot = self._translate(texts, self.tok_f, self.m_f, 1, sample=False)
        back = self._translate(pivot, self.tok_b, self.m_b, n, sample=True)
        return [[p.lower() for p in back[i * n:(i + 1) * n]] for i in range(len(texts))]


class BackTranslationAttack(Attack):
    """Sentence-level attack: among round-trip paraphrases, keep one that flips the prediction.

    Among flipping paraphrases we pick the closest to the original (fewest changed words), so
    the perturbation stays as small as possible.
    """

    name, level = "backtranslation", "sentence"

    def __init__(self, pivots: tuple[str, ...] = ("fr", "de"), num_return: int = 5,
                 max_perturb_ratio: float = 1.0, seed: int = 0, device: str = "cpu") -> None:
        super().__init__(max_perturb_ratio, seed)
        self.pivots, self.num_return, self.device = pivots, num_return, device
        self._translators: dict[str, BackTranslator] = {}

    def _paraphrases(self, text: str) -> list[str]:
        """Distinct paraphrases of ``text`` through every pivot language."""
        out: list[str] = []
        for p in self.pivots:
            if p not in self._translators:
                self._translators[p] = BackTranslator(p, self.device, self.num_return)
            out += self._translators[p].paraphrases([text])[0]
        return sorted({o for o in out if o.strip() and o != text})

    def attack(self, clf: Classifier, text: str, label: int) -> AttackResult:
        """Keep the closest paraphrase that flips the prediction (or the most damaging one)."""
        q0 = clf.n_queries
        n_words = len(text.split())
        probs = clf.predict_proba([text])[0]
        pred, conf0 = int(probs.argmax()), float(probs[label])
        if pred != label:
            return self._skipped(text, label, pred, conf0, n_words)
        cands = [c for c in self._paraphrases(text)
                 if word_change_count(text, c) <= self.max_perturb_ratio * n_words]
        if not cands:
            return AttackResult(text, text, label, pred, pred, "failed", clf.n_queries - q0, n_words, 0,
                                conf0, conf0, attack_name=self.name)
        tp = clf.predict_proba(cands)
        flips = [j for j in range(len(cands)) if tp[j].argmax() != label]
        if flips:
            j = min(flips, key=lambda k: word_change_count(text, cands[k]))
            status = "success"
        else:
            j = int(tp[:, label].argmin())
            status = "failed"
        return AttackResult(text, cands[j], label, pred, int(tp[j].argmax()), status, clf.n_queries - q0,
                            n_words, word_change_count(text, cands[j]), conf0, float(tp[j, label]),
                            [(-1, text, cands[j])], self.name)


class TextAttackAttack(Attack):
    """Run a published TextAttack recipe on our ``TextClassifier`` (optional dependency)."""

    RECIPES = {"textfooler": "TextFoolerJin2019", "deepwordbug": "DeepWordBugGao2018",
               "pwws": "PWWSRen2019", "bae": "BAEGarg2019"}

    def __init__(self, recipe: str = "textfooler", query_budget: int | None = None, seed: int = 0) -> None:
        super().__init__(1.0, seed)
        if recipe not in self.RECIPES:
            raise ValueError(f"recipe must be one of {list(self.RECIPES)}")
        self.recipe, self.query_budget = recipe, query_budget
        self.name = f"ta_{recipe}"
        self.level = "char" if recipe == "deepwordbug" else "word"
        self._built: tuple | None = None

    def _build(self, clf: Any) -> Any:
        """Build (once per model) the TextAttack recipe around a wrapper of ``clf``."""
        if self._built is None or self._built[0] is not clf:
            import textattack
            from textattack import attack_recipes
            from textattack.models.wrappers import ModelWrapper

            class _Wrapper(ModelWrapper):
                """Exposes ``TextClassifier.predict_proba`` with TextAttack's API."""

                def __init__(self, c: Any) -> None:
                    self.model, self.clf = c.net, c

                def __call__(self, text_list: list[str]) -> np.ndarray:
                    return self.clf.predict_proba(list(text_list))

            attack = getattr(attack_recipes, self.RECIPES[self.recipe]).build(_Wrapper(clf))
            if self.query_budget:
                attack.goal_function.query_budget = self.query_budget
            textattack.shared.utils.set_seed(self.seed)
            self._built = (clf, attack)
        return self._built[1]

    def attack(self, clf: Any, text: str, label: int) -> AttackResult:
        """Run the recipe on one example and convert its result to :class:`AttackResult`."""
        from textattack.attack_results import FailedAttackResult, SkippedAttackResult, SuccessfulAttackResult

        attack = self._build(clf)
        q0 = clf.n_queries
        res = attack.attack(text, label)
        orig, pert = res.original_result, res.perturbed_result
        n_words = len(orig.attacked_text.words)
        changed = sorted(orig.attacked_text.all_words_diff(pert.attacked_text))
        status = ("success" if isinstance(res, SuccessfulAttackResult)
                  else "skipped" if isinstance(res, SkippedAttackResult)
                  else "failed" if isinstance(res, FailedAttackResult) else "failed")
        changes = [(i, orig.attacked_text.words[i], pert.attacked_text.words[i]) for i in changed
                   if i < len(pert.attacked_text.words)]
        return AttackResult(text, pert.attacked_text.text, label, int(orig.output), int(pert.output), status,
                            clf.n_queries - q0, n_words, len(changed), float(orig.raw_output[label]),
                            float(pert.raw_output[label]), changes, self.name)


def get_attack(name: str, **kwargs: Any) -> Attack:
    """Factory: ``char``, ``synonym``, ``backtranslation`` or ``ta_<recipe>`` (e.g. ``ta_textfooler``)."""
    if name == "char":
        return CharAttack(**kwargs)
    if name == "synonym":
        return SynonymAttack(**kwargs)
    if name == "backtranslation":
        return BackTranslationAttack(**kwargs)
    if name.startswith("ta_"):
        kwargs.pop("max_perturb_ratio", None)
        kwargs.pop("max_candidates", None)
        return TextAttackAttack(recipe=name[3:], **kwargs)
    raise ValueError(f"Unknown attack {name!r}")
