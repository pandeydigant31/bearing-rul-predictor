"""RUL (Remaining Useful Life) prediction models.

Two approaches:
    1. Random Forest on hand-crafted vibration features (baseline)
    2. 1D-CNN + LSTM on feature sequences (deep learning)
"""

import torch
import torch.nn as nn
import numpy as np


class HealthIndexModel:
    """Construct a Health Index (HI) from multivariate features.

    HI = 0 (healthy) → 1 (failure). Used as the target for RUL models.
    Uses min-max normalization per feature on the training set.
    """

    def __init__(self):
        self.min_vals = None
        self.max_vals = None

    def fit(self, features_healthy):
        """Fit on early (healthy) data to establish baseline bounds."""
        self.min_vals = np.min(features_healthy, axis=0)
        self.max_vals = np.max(features_healthy, axis=0)

    def transform(self, features):
        """Compute HI: deviation from healthy baseline, clipped to [0, 1]."""
        # Distance from healthy center, normalized
        center = (self.min_vals + self.max_vals) / 2
        scale = (self.max_vals - self.min_vals) / 2 + 1e-10
        deviation = np.abs(features - center) / scale
        hi = np.mean(deviation, axis=1)  # average across features
        # Normalize to [0, 1]
        hi = (hi - hi.min()) / (hi.max() - hi.min() + 1e-10)
        return hi


class CNNLSTM(nn.Module):
    """1D-CNN + LSTM for sequence-to-scalar RUL prediction.

    Processes a window of feature vectors:
        features (seq_len, n_features)
        → 1D-CNN (local patterns)
        → LSTM (temporal dynamics)
        → FC (RUL prediction)
    """

    def __init__(self, n_features, hidden_dim=64, n_lstm_layers=2, dropout=0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=64, hidden_size=hidden_dim,
            num_layers=n_lstm_layers, batch_first=True, dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        """x: (batch, seq_len, n_features) → (batch, 1) RUL prediction."""
        # CNN expects (batch, channels, length)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        # Back to (batch, seq_len//2, 64) for LSTM
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        # Use last timestep
        x = lstm_out[:, -1, :]
        return self.fc(x)
