"""Models: persistence and ridge baselines, and the compact Transformer."""
import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn


def persistence(n, n_horizons):
    """Predict no change from the glucose value at meal time."""
    return np.zeros((n, n_horizons), dtype=np.float32)


def fit_ridge(hist, meal, y, alpha=1.0):
    return Ridge(alpha=alpha).fit(np.hstack([hist, meal]), y)


class GlucoseTransformer(nn.Module):
    """One meal token + one token per CGM step -> glucose deltas at each horizon."""

    def __init__(self, n_meal_feats, n_horizons, history_steps,
                 d_model=32, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.cgm_proj = nn.Linear(1, d_model)
        self.meal_proj = nn.Linear(n_meal_feats, d_model)
        self.pos = nn.Parameter(torch.zeros(1, history_steps + 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_horizons)

    def forward(self, history, meal):
        tokens = torch.cat([self.meal_proj(meal)[:, None], self.cgm_proj(history[..., None])], dim=1)
        return self.head(self.encoder(tokens + self.pos)[:, 0])
