"""Packed, unidirectional stroke-sequence classifier shared by the four LSTM conditions."""

from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from . import config


class StrokeLSTM(nn.Module):
    def __init__(self, dropout: float = config.DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            3,
            config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(config.HIDDEN_SIZE, config.NUM_CLASSES)

    def forward(self, inputs: Tensor, lengths: Tensor) -> Tensor:
        """Return logits in original batch order. Lengths count all post-transform points."""
        packed = pack_padded_sequence(
            inputs, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.head(self.dropout(hidden[-1]))
