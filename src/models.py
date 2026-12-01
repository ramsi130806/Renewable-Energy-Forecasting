"""
PyTorch Neural Network Architectures for Hybrid Solar & Wind Forecasting:
1. MLPForecaster (Multi-Layer Perceptron with BatchNorm, ReLU/GELU, and Dropout)
2. LSTMForecaster (Multi-layer Long Short-Term Memory sequence model with Attention/Head)
3. GRUForecaster (Multi-layer Gated Recurrent Unit sequence model)
"""

import torch
import torch.nn as nn


class MLPForecaster(nn.Module):
    """
    Feed-forward Multi-Layer Perceptron (MLP) operating on current weather + cyclical time + lag features.
    Predicts [solar_cf, wind_cf] in [0, 1].
    """
    def __init__(self, input_dim: int, hidden_dims=(128, 64, 32), output_dim: int = 2, dropout: float = 0.2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())  # Capacity factor is bounded in [0, 1]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If passed a 3D sequence tensor (batch, seq_len, features), take the latest step
        if x.dim() == 3:
            x = x[:, -1, :]
        return self.net(x)


class LSTMForecaster(nn.Module):
    """
    Sequence-to-One Long Short-Term Memory (LSTM) network operating on 24-hour sliding windows
    of meteorological & historical generation features.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Skip connection combining last step raw features with LSTM temporal representation
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x_seq)
        last_hidden = lstm_out[:, -1, :]
        last_input = x_seq[:, -1, :]
        combined = torch.cat([last_hidden, last_input], dim=-1)
        return self.head(combined)


class GRUForecaster(nn.Module):
    """
    Sequence-to-One Gated Recurrent Unit (GRU) network operating on 24-hour sliding windows.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x_seq)
        last_hidden = gru_out[:, -1, :]
        last_input = x_seq[:, -1, :]
        combined = torch.cat([last_hidden, last_input], dim=-1)
        return self.head(combined)
