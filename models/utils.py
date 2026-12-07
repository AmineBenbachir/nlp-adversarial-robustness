"""Uniform ``TextClassifier`` interface shared by training, attacks, evaluation and the demo.

Every model, whatever its architecture, is used through the same three calls:
``encode(texts)`` -> tensors, ``logits(batch)`` -> logits, ``predict_proba(texts)`` -> numpy.
This is what lets the same attack code target a CNN, a BiLSTM or RoBERTa.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from models.advanced import TransformerClassifier
from models.baseline import BiLSTM, TextCNN
from src.preprocessing import Vocab

VOCAB_MODELS = {"cnn": TextCNN, "lstm": BiLSTM}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    """``"auto"`` picks CUDA when available, otherwise CPU; any other value is used as is."""
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


class TextClassifier:
    """Wraps a network and its text encoder (vocabulary or HF tokenizer).

    Attributes:
        kind: ``"cnn"``, ``"lstm"`` or ``"transformer"``.
        n_queries: number of texts scored by ``predict_proba`` since the last reset
            (used to report attack cost).
    """

    def __init__(
        self,
        kind: str,
        net: nn.Module,
        num_classes: int,
        max_len: int,
        device: torch.device,
        vocab: Vocab | None = None,
        tokenizer: Any = None,
        hparams: dict | None = None,
        label_names: list[str] | None = None,
    ) -> None:
        self.kind = kind
        self.net = net.to(device)
        self.num_classes = num_classes
        self.max_len = max_len
        self.device = device
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.hparams = hparams or {}
        self.label_names = label_names or [str(i) for i in range(num_classes)]
        self.n_queries = 0

    # ------------------------------------------------------------------ encoding / forward
    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Turn raw texts into a batch of tensors on ``self.device``."""
        if self.kind in VOCAB_MODELS:
            seqs = [self.vocab.encode(t, self.max_len) for t in texts]
            width = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), width), self.vocab.pad_id, dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s)
            return {"input_ids": ids.to(self.device)}
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def logits(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass on an encoded batch (gradients enabled: used for training)."""
        if self.kind in VOCAB_MODELS:
            return self.net(batch["input_ids"])
        return self.net(**batch)

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Class probabilities, shape ``(len(texts), num_classes)``."""
        self.net.eval()
        self.n_queries += len(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            logits = self.logits(self.encode(texts[i : i + batch_size]))
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.num_classes))

    def predict(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Predicted class index for each text."""
        return self.predict_proba(texts, batch_size).argmax(axis=1)

    # ------------------------------------------------------------------ info
    @property
    def num_parameters(self) -> int:
        """Total number of parameters of the network."""
        return sum(p.numel() for p in self.net.parameters())

    @property
    def size_mb(self) -> float:
        """Size of the weights in memory, in MB."""
        return sum(p.numel() * p.element_size() for p in self.net.parameters()) / 1024**2

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir: str | Path) -> None:
        """Save weights, encoder (vocabulary or tokenizer) and metadata to ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"kind": self.kind, "num_classes": self.num_classes, "max_len": self.max_len,
                "hparams": self.hparams, "label_names": self.label_names}
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.kind in VOCAB_MODELS:
            self.vocab.save(out / "vocab.json")
            torch.save(self.net.state_dict(), out / "model.pt")
        else:
            self.net.model.save_pretrained(out / "hf")
            self.tokenizer.save_pretrained(out / "hf")

    @classmethod
    def load(cls, model_dir: str | Path, device: str | torch.device = "auto") -> TextClassifier:
        """Rebuild a classifier saved with :meth:`save`."""
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        device = get_device(device) if isinstance(device, str) else device
        kind, hp = meta["kind"], meta["hparams"]
        if kind in VOCAB_MODELS:
            vocab = Vocab.load(model_dir / "vocab.json")
            net = VOCAB_MODELS[kind](len(vocab), meta["num_classes"], pad_id=vocab.pad_id, **hp)
            net.load_state_dict(torch.load(model_dir / "model.pt", map_location=device))
            return cls(kind, net, meta["num_classes"], meta["max_len"], device, vocab=vocab,
                       hparams=hp, label_names=meta["label_names"])
        from transformers import AutoTokenizer

        net = TransformerClassifier(str(model_dir / "hf"), meta["num_classes"])
        tok = AutoTokenizer.from_pretrained(model_dir / "hf")
        return cls(kind, net, meta["num_classes"], meta["max_len"], device, tokenizer=tok,
                   hparams=hp, label_names=meta["label_names"])


def build_classifier(
    model_cfg: dict,
    train_texts: list[str],
    num_classes: int,
    device: torch.device,
    label_names: list[str] | None = None,
) -> TextClassifier:
    """Create a fresh (untrained) classifier from the ``model`` section of a config."""
    kind = model_cfg["type"]
    max_len = model_cfg.get("max_len", 128)
    hp = dict(model_cfg.get("hparams", {}))
    if kind in VOCAB_MODELS:
        vocab = Vocab.build(train_texts, min_freq=model_cfg.get("min_freq", 1),
                            max_size=model_cfg.get("vocab_size"))
        if "kernel_sizes" in hp:
            hp["kernel_sizes"] = tuple(hp["kernel_sizes"])
        net = VOCAB_MODELS[kind](len(vocab), num_classes, pad_id=vocab.pad_id, **hp)
        return TextClassifier(kind, net, num_classes, max_len, device, vocab=vocab, hparams=hp,
                              label_names=label_names)
    if kind == "transformer":
        from transformers import AutoTokenizer

        name = model_cfg["name"]
        net = TransformerClassifier(name, num_classes, dropout=hp.get("dropout"))
        tok = AutoTokenizer.from_pretrained(name)
        return TextClassifier(kind, net, num_classes, max_len, device, tokenizer=tok,
                              hparams={"name": name}, label_names=label_names)
    raise ValueError(f"Unknown model type: {kind!r} (expected cnn, lstm or transformer)")
