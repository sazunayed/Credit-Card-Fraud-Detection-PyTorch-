import torch
import torch.nn as nn
import config


class FraudNet(nn.Module):
    def __init__(
        self,
        input_dim: int = config.N_FEATURES,
        hidden_dims: list = config.HIDDEN_DIMS,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()

        layers = []
        in_dim = input_dim

        for out_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = out_dim

        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
