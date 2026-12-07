"""Unit tests for the critical components: preprocessing, model forward passes, metrics,
attacks and defenses. Run with ``pytest -q`` (no GPU or internet needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from models.baseline import BiLSTM, TextCNN
from models.utils import TextClassifier, build_classifier, set_seed
from src.attacks import KEYBOARD_NEIGHBORS, CharAttack, word_change_count
from src.config import deep_merge, load_config
from src.defenses import augment_split
from src.evaluation import attack_metrics, bootstrap_ci, mcnemar, seed_summary
from src.preprocessing import Split, Vocab, tokenize

POS = ["great", "wonderful", "excellent", "superb", "brilliant"]
NEG = ["awful", "terrible", "boring", "dreadful", "horrible"]


class KeywordClassifier:
    """Deterministic stand-in for a model: positive iff it sees more positive than negative words."""

    num_classes, label_names = 2, ["negative", "positive"]

    def __init__(self) -> None:
        self.n_queries = 0

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Logistic score of (#positive - #negative) keywords."""
        self.n_queries += len(texts)
        out = []
        for t in texts:
            w = t.split()
            score = sum(x in POS for x in w) - sum(x in NEG for x in w)
            p = 1 / (1 + np.exp(-2 * score))
            out.append([1 - p, p])
        return np.array(out)


# ------------------------------------------------------------------------------ preprocessing
def test_tokenize_keeps_clitics_and_splits_punctuation():
    """Tokenizer lower-cases, keeps clitics and splits punctuation."""
    assert tokenize("It does n't  WORK, really!") == ["it", "does", "n't", "work", ",", "really", "!"]


def test_vocab_encode_unknown_truncation_and_roundtrip(tmp_path):
    """Vocabulary ordering, unknown words, truncation and save/load."""
    vocab = Vocab.build(["good movie", "bad movie", "movie"], min_freq=1)
    assert vocab.itos[:2] == ["<pad>", "<unk>"]
    assert vocab.itos[2] == "movie"  # most frequent first
    assert vocab.encode("good zzz", max_len=10) == [vocab.stoi["good"], vocab.unk_id]
    assert len(vocab.encode("movie " * 50, max_len=8)) == 8
    assert vocab.encode("", max_len=5) == [vocab.unk_id]  # never empty
    vocab.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == vocab.itos


def test_split_subset_is_deterministic():
    """Subsampling is reproducible for a given seed."""
    s = Split([f"t{i}" for i in range(100)], [i % 2 for i in range(100)])
    assert s.subset(10, seed=1).texts == s.subset(10, seed=1).texts
    assert len(s.subset(None)) == 100


# ------------------------------------------------------------------------------ models
@pytest.mark.parametrize("cls", [TextCNN, BiLSTM])
def test_forward_shapes_and_padding_invariance(cls):
    """Forward pass shapes, very short inputs, and padding invariance of the BiLSTM."""
    set_seed(0)
    net = cls(vocab_size=50, num_classes=3, pad_id=0).eval()
    x = torch.randint(1, 50, (4, 7))
    assert net(x).shape == (4, 3)
    # very short input (shorter than the CNN kernels) must still work
    assert net(torch.tensor([[5]])).shape == (1, 3)
    # Padding must not change the output (BiLSTM: packing, CNN: masked max-pooling), otherwise
    # a sentence's prediction would depend on the other sentences of its batch.
    padded = torch.cat([x, torch.zeros(4, 9, dtype=torch.long)], dim=1)
    assert torch.allclose(net(x), net(padded), atol=1e-5)
    short = torch.tensor([[7, 8]])
    assert torch.allclose(net(short), net(torch.tensor([[7, 8, 0, 0, 0, 0, 0, 0]])), atol=1e-5)


@pytest.mark.parametrize("kind", ["cnn", "lstm"])
def test_classifier_predict_save_load(kind, tmp_path):
    """Probabilities sum to 1, queries are counted, save/load preserves outputs."""
    set_seed(0)
    cfg = {"type": kind, "max_len": 16, "hparams": {"emb_dim": 16}}
    clf = build_classifier(cfg, ["good movie", "bad film"], 2, torch.device("cpu"))
    probs = clf.predict_proba(["good movie", "unknown words here", "bad"])
    assert probs.shape == (3, 2) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert clf.n_queries == 3
    clf.save(tmp_path / "m")
    clf2 = TextClassifier.load(tmp_path / "m", device="cpu")
    assert np.allclose(clf2.predict_proba(["good movie"]), clf.predict_proba(["good movie"]), atol=1e-6)


# ------------------------------------------------------------------------------ metrics
def test_bootstrap_ci_contains_mean():
    """The bootstrap interval contains the sample mean."""
    mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1], seed=0)
    assert lo <= mean <= hi and mean == pytest.approx(0.75)


def test_mcnemar_identical_and_different():
    """McNemar: p=1 for identical classifiers, tiny p for very different ones."""
    a = np.array([1, 1, 0, 1, 0, 1], bool)
    assert mcnemar(a, a)["p_value"] == 1.0
    a = np.array([1] * 40 + [0] * 10, bool)
    b = np.array([0] * 30 + [1] * 10 + [0] * 10, bool)  # b=30, c=0
    r = mcnemar(a, b)
    assert (r["b"], r["c"], r["test"]) == (30, 0, "chi2") and r["p_value"] < 1e-5


def test_seed_summary():
    """Mean and t-interval over seeds."""
    s = seed_summary([0.8, 0.82, 0.84])
    assert s["mean"] == pytest.approx(0.82) and s["ci_low"] < 0.82 < s["ci_high"]


# ------------------------------------------------------------------------------ attacks
def test_char_candidates_are_valid_typos():
    """Typos differ from the word by one edit; keyboard neighbours are physical."""
    import random

    cands = CharAttack(max_candidates=10).candidates("wonderful", random.Random(0))
    assert cands and "wonderful" not in cands
    assert all(abs(len(c) - len("wonderful")) <= 1 for c in cands)
    assert set(KEYBOARD_NEIGHBORS["a"]) == set("qwsz")


def test_char_attack_flips_keyword_model_and_respects_budget():
    """The char attack flips a simple model, within budget, without touching stopwords."""
    clf = KeywordClassifier()
    text, label = "the acting was great and the story was wonderful too", 1
    res = CharAttack(max_perturb_ratio=0.3, seed=0).attack(clf, text, label)
    assert res.status == "success"
    assert res.perturbed_pred == 0 and res.original_pred == 1
    assert res.num_changed_words <= int(np.ceil(0.3 * len(text.split())))
    # stopwords are never modified
    assert all(old not in {"the", "and", "was"} for _, old, _ in res.changes)
    assert res.num_queries > 0


def test_attack_skips_misclassified_and_metrics():
    """Misclassified examples are skipped; metrics are consistent."""
    clf = KeywordClassifier()
    attack = CharAttack(max_perturb_ratio=0.3)
    results = attack.run(clf, ["a great film", "a terrible film", "it is boring"], [1, 1, 0], progress=False)
    assert results[1].status == "skipped"  # model says negative, label positive
    m = attack_metrics(results)
    assert m["clean_accuracy"] == pytest.approx(2 / 3)
    assert 0 <= m["adversarial_accuracy"] <= m["clean_accuracy"]


def test_word_change_count():
    """Word-level edit count used for sentence-level attacks."""
    assert word_change_count("a b c d", "a b c d") == 0
    assert word_change_count("a b c d", "a x c d") == 1


# ------------------------------------------------------------------------------ defenses / config
def test_augment_split_adds_perturbed_copies():
    """Augmentation adds labelled perturbed copies, deterministically."""
    s = Split(["the movie was great fun", "a truly awful experience"], [1, 0])
    aug = augment_split(s, method="char", n_aug=2, p=0.3, seed=0)
    assert len(aug) == 6 and aug.labels[2:] == [1, 0, 1, 0]
    assert aug.texts[2] != s.texts[0]
    assert augment_split(s, "char", 2, 0.3, seed=0).texts == aug.texts  # deterministic


def test_config_inheritance_and_overrides(tmp_path):
    """Config ``base:`` inheritance and dotted command-line overrides."""
    (tmp_path / "base.yaml").write_text("train: {lr: 0.001, epochs: 3}\nmodel: {type: cnn}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\ntrain: {epochs: 5}\n")
    cfg = load_config(tmp_path / "child.yaml", ["train.lr=3e-5", "model.max_len=32"])
    assert cfg["train"] == {"lr": 3e-5, "epochs": 5}
    assert cfg["model"] == {"type": "cnn", "max_len": 32}
    assert deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}


def test_synonyms_respect_pos_and_inflection():
    """Synonyms keep the part of speech and inflection; function words are excluded."""
    pytest.importorskip("nltk")
    from src.attacks import wordnet_synonyms

    try:
        syns = wordnet_synonyms("moves", "VBZ")
    except LookupError:
        pytest.skip("WordNet data not downloaded")
    assert "goes" in syns and "go" not in syns  # inflection matched
    assert wordnet_synonyms("the", "DT") == ()  # function words never substituted
    assert "bully" not in wordnet_synonyms("great", "JJ")  # noun sense excluded for an adjective


def test_transformer_classifier_with_tiny_local_bert(tmp_path):
    """Exercise the Hugging Face path offline with a randomly initialised 2-layer BERT."""
    transformers = pytest.importorskip("transformers")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "movie", "a"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = transformers.BertTokenizer(str(tmp_path / "vocab.txt"))
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=32)
    transformers.BertForSequenceClassification(cfg).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")

    clf = build_classifier({"type": "transformer", "name": str(tmp_path / "tiny"), "max_len": 16},
                           [], 2, torch.device("cpu"))
    probs = clf.predict_proba(["a good movie", "bad"])
    assert probs.shape == (2, 2)
    clf.save(tmp_path / "run")
    clf2 = TextClassifier.load(tmp_path / "run", device="cpu")
    assert np.allclose(clf2.predict_proba(["a good movie"]), clf.predict_proba(["a good movie"]), atol=1e-5)


def test_error_analysis_categorisation(tmp_path):
    """Linguistic cue detection and clean-error categorisation (incl. empty case)."""
    from src.error_analysis import categorize_clean_errors, text_flags

    assert text_flags("it is n't good , but fun")["has_negation"]
    assert text_flags("it is n't good , but fun")["has_contrast"]
    p = tmp_path / "pred.csv"
    p.write_text("text,label,pred,confidence\nnot a good film,0,1,0.9\na fine film,1,1,0.8\n")
    err = categorize_clean_errors(str(p))
    assert len(err) == 1 and err.iloc[0]["suggested_category"] == "negation"
    p.write_text("text,label,pred,confidence\na fine film,1,1,0.8\n")
    assert categorize_clean_errors(str(p)).empty


def test_backtranslation_attack_selection_logic():
    """The translation models are replaced by fixed paraphrases: checks the selection rules
    (closest flipping paraphrase wins, budget filter, failure path)."""
    from src.attacks import BackTranslationAttack

    class FakeBT(BackTranslationAttack):
        """Back-translation attack with canned paraphrases."""

        def __init__(self, paras: list[str], **kw: float) -> None:
            super().__init__(**kw)
            self.paras = paras

        def _paraphrases(self, text: str) -> list[str]:
            return self.paras

    clf, text = KeywordClassifier(), "the film is great and fun"
    far_flip = "honestly this movie was boring and also quite awful overall"
    near_flip = "the film is boring and fun"
    res = FakeBT([far_flip, near_flip, "the movie is great and fun"]).attack(clf, text, 1)
    assert res.status == "success" and res.perturbed_text == near_flip and res.num_changed_words == 1
    res = FakeBT([far_flip], max_perturb_ratio=0.5).attack(clf, text, 1)  # too many changes -> filtered
    assert res.status == "failed" and res.perturbed_text == text


def test_transfer_rate(tmp_path):
    """Transfer rate counts adversarial texts that also fool a second model."""
    from src.evaluation import transfer_rate

    class Target(KeywordClassifier):
        """Keyword model with ``predict``."""

        def predict(self, texts: list[str]) -> np.ndarray:
            return self.predict_proba(texts).argmax(1)

    csv = tmp_path / "a.csv"
    pd.DataFrame({"status": ["success", "success", "failed"], "label": [1, 1, 1],
                  "original_text": ["a great film", "a great film", "x"],
                  "perturbed_text": ["a terrible film", "a great movie", "x"]}).to_csv(csv, index=False)
    r = transfer_rate(csv, Target())
    assert r["n_source_adversarial"] == 2 and r["n_evaluated"] == 2
    assert r["transfer_rate"] == pytest.approx(0.5)  # only the first one also fools the target
