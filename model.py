"""PyTorch multilayer perceptron for mental health risk classification."""

import torch
from torch import nn


class MentalHealthNet(nn.Module):
    """4-layer deep neural network (3 hidden layers + output) for tabular data.

    Architecture:
        Input (12) -> Linear(64) -> BatchNorm -> ReLU -> Dropout(0.2)
                   -> Linear(32) -> BatchNorm -> ReLU -> Dropout(0.2)
                   -> Linear(16) -> ReLU
                   -> Linear(3)  (class logits)
    """

    def __init__(
        self,
        input_dim: int = 12,
        num_classes: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
