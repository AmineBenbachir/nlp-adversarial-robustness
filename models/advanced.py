"""Pre-trained transformer classifiers (BERT, DistilBERT, RoBERTa...) from Hugging Face."""

from __future__ import annotations

import torch
from torch import nn


class TransformerClassifier(nn.Module):
    """Thin wrapper around ``AutoModelForSequenceClassification``.

    ``forward`` takes the tokenizer outputs (``input_ids``, ``attention_mask``...) and
    returns logits, so it can be trained with the same loop as the baselines.
    """

    def __init__(self, model_name: str, num_classes: int, dropout: float | None = None) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModelForSequenceClassification

        config = AutoConfig.from_pretrained(model_name, num_labels=num_classes)
        if dropout is not None:  # names differ across architectures
            for attr in ("hidden_dropout_prob", "dropout", "seq_classif_dropout"):
                if hasattr(config, attr):
                    setattr(config, attr, dropout)
        self.model_name = model_name
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Tokenizer outputs (``input_ids``, ``attention_mask``...) -> logits ``(B, num_classes)``."""
        return self.model(**inputs).logits
