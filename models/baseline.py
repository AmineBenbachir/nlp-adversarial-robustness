"""Non-transformer baselines: a convolutional (Kim, 2014) and a recurrent (BiLSTM) classifier.

Both take a padded LongTensor of token ids ``(batch, seq_len)`` and return logits
``(batch, num_classes)``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    """CNN for sentence classification (Kim, 2014): parallel 1D convolutions + max-pooling."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_id: int = 0,
        emb_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes)
        self.max_kernel = max(kernel_sizes)
        self.pad_id = pad_id
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids ``(B, T)`` -> logits ``(B, num_classes)``.

        Max-pooling only covers windows that start inside the real sentence, so the output
        of a sentence does not depend on how much padding its batch adds (padding invariance).
        """
        lengths = (input_ids != self.pad_id).sum(dim=1)  # real lengths, before extra padding
        # Pad very short inputs so that every kernel fits at least once.
        if input_ids.size(1) < self.max_kernel:
            pad = input_ids.new_full((input_ids.size(0), self.max_kernel - input_ids.size(1)), self.pad_id)
            input_ids = torch.cat([input_ids, pad], dim=1)
        x = self.embedding(input_ids).transpose(1, 2)  # (B, E, T)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x))  # (B, F, T - k + 1)
            n_valid = (lengths - conv.kernel_size[0] + 1).clamp(min=1)  # windows starting in the sentence
            mask = torch.arange(h.size(2), device=h.device)[None, :] < n_valid[:, None]  # (B, T - k + 1)
            pooled.append(h.masked_fill(~mask[:, None, :], float("-inf")).amax(dim=2))  # (B, F)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    """Bidirectional LSTM; the final forward and backward hidden states feed a linear layer."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_id: int = 0,
        emb_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids ``(B, T)`` (padded with ``pad_id``) -> logits ``(B, num_classes)``."""
        lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.embedding(input_ids), lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)  # h_n: (num_layers * 2, B, H)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)  # last layer, both directions
        return self.fc(self.dropout(h))
