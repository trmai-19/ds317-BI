"""Weekly adapted ANN-LSTM: four clicks-week steps plus the remaining static F columns."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ModelAdapter(nn.Module):
    def __init__(self, numeric_width: int, cardinalities: list[int], params: dict):
        super().__init__()
        self.cardinalities = list(cardinalities)
        hidden = int(params["lstm_hidden"])
        self.lstm = nn.LSTM(1, hidden, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(float(params["dropout"]))
        self.dense = nn.Linear(hidden + numeric_width + sum(cardinalities), 100)
        self.output = nn.Linear(100, 4)

    def forward(self, sequence, numeric, categorical):
        if sequence.ndim != 3 or sequence.shape[1:] != (4, 1):
            raise ValueError("ANN-LSTM expects sequence [batch,4,1]")
        _, (hidden, _) = self.lstm(sequence)
        parts = [numeric]
        parts.extend(F.one_hot(categorical[:, i], size).float()
                     for i, size in enumerate(self.cardinalities))
        static = torch.cat(parts, dim=1)
        return self.output(F.relu(self.dense(torch.cat((self.dropout(hidden[-1]), static), dim=1))))

    @staticmethod
    def probabilities(logits):
        return torch.softmax(logits, dim=1)

    @staticmethod
    def loss(logits, target, weights):
        return F.cross_entropy(logits, target, weight=weights)


def class_weights(target, condition, device):
    if condition == "S0":
        return None
    if condition != "S1":
        raise ValueError(condition)
    counts = torch.bincount(target, minlength=4).float()
    if (counts == 0).any():
        raise ValueError("Missing class in fit set")
    return (len(target) / (4 * counts)).to(device)
