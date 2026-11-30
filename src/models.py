import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
import torch
from torch import nn

import time

from data import NB_SAMPLES, N_HORIZONS


# Every model follows the same interface:
#   fit(X, y)  -> trains on normalised train arrays, returns self
#   predict(X) -> normalised predictions, shape (n, n_horizons)


class PersistenceModel:
    """Predicts the anchor glucose (last history value) for every horizon."""

    def __init__(self, n_horizons=N_HORIZONS):
        self.n_horizons = n_horizons

    def fit(self, X, y):
        # Nothing to learn
        return self

    def predict(self, X):
        return np.repeat(X[:, -1:], self.n_horizons, axis=1)

class MeanModel:
    """Predicts the training mean of the target for every example (e.g. the average change after a meal)."""

    def fit(self, X, y):
        self.mean_ = np.asarray(y).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean_, (len(X), 1))


class RidgeRegressionModel:
    """Ridge regression model for predicting glucose levels."""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=self.alpha)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

class GradientBoostingModel:
    """Gradient Boosting model for predicting glucose levels."""

    def __init__(self, random_state=42):
        # Fixed seed: with > 10,000 samples the internal early-stopping split is random
        self.model = MultiOutputRegressor(HistGradientBoostingRegressor(random_state=random_state))

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

class CGMHistTransformerModel(nn.Module):
    """Transformer model that only uses the CGM history to predict the future curves"""

    def __init__(self,d_model=32,num_heads=8, dropout=0.1, hidden_layer = 64):
        super().__init__()
        self.d_model = d_model
        self.v_proj = nn.Linear(1,d_model)
        self.pos_table = nn.Embedding(NB_SAMPLES, d_model)

        # MHA layer
        self.norm_1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)

        # MLP layer 
        self.norm_2 = nn.LayerNorm(d_model)
        self.linear_1 = nn.Linear(d_model,hidden_layer)
        self.activation_func = nn.ReLU()
        self.linear_2 = nn.Linear(hidden_layer,d_model)

        # Output
        self.readout = nn.Linear(d_model,1)
        self.horizon_head = nn.Linear(NB_SAMPLES, N_HORIZONS)

    def forward(self, x):
        # x: (batch, 48) normalised glucose history
        x = x.unsqueeze(-1)                                    # (batch, 48, 1)
        positions = torch.arange(x.shape[1], device=x.device)
        tokens = self.v_proj(x) + self.pos_table(positions)    # (batch, 48, d)

        # Block 1: layer norm -> MHA -> skip connection
        h = self.norm_1(tokens)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        tokens = tokens + attn_out

        # Block 2: layer norm -> MLP (per token) -> skip connection
        h = self.norm_2(tokens)
        h = self.linear_2(self.activation_func(self.linear_1(h)))
        tokens = tokens + h

        # Read one number per token, then map the 48 slots to 8 horizons
        per_token = self.readout(tokens).squeeze(-1)           # (batch, 48)
        return self.horizon_head(per_token)                     # (batch, 8)

    def fit(self, X, y, lr=1e-3, epochs=20, batch_size=256):
        # Loss is MSE as a placeholder, not yet validated (see decision log)
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.train()
        start_time = time.perf_counter()

        print(f"Start training")
        for e in range(epochs):
            order = torch.randperm(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx]), y[idx])
                loss.backward()
                optimizer.step()

            print(f"finished epoch {e} at {(time.perf_counter() - start_time) * 1000:.3f} ms")
            
        return self

    def predict(self, X):
        self.eval()
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32))
        return pred.numpy()

class MealTransformerModel(nn.Module):
    """Transformer model that only uses the meal history to predict the future curves"""

    def __init__(self, n_features, d_model=32,num_heads=8, dropout=0.1, hidden_layer = 64):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(n_features, d_model)   # one token = one meal (nutrients + timing + flag)

        # MHA layer
        self.norm_1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)

        # MLP layer 
        self.norm_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_layer), 
            nn.ReLU(), 
            nn.Linear(hidden_layer, d_model))

        # Output
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_HORIZONS)

    def forward(self, x, pad_mask):
        # x: (batch, MAX_MEALS, F), pad_mask: (batch, MAX_MEALS), True = padding
        tokens = self.in_proj(x)

        # Block 1: layer norm -> MHA -> skip connection
        h = self.norm_1(tokens)
        attn_out, _ = self.mha(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        tokens = tokens + attn_out

        # Block 2: layer norm -> MLP (per token) -> skip connection
        tokens = tokens + self.mlp(self.norm_2(tokens))

        # Read out from token 0 (the current meal)
        current = self.norm_out(tokens[:, 0])           # (batch, d_model)
        return self.head(current)                       # (batch, 8)

    def fit(self, X, M, y, lr=1e-3, epochs=20, batch_size=256):
        # Loss is MSE as a placeholder, not yet validated (see decision log)
        X = torch.as_tensor(X, dtype=torch.float32)
        M = torch.as_tensor(M, dtype=torch.bool)
        y = torch.as_tensor(y, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.train()
        start_time = time.perf_counter()

        print(f"Start training")
        for e in range(epochs):
            order = torch.randperm(len(X))
            total = 0.0
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx], M[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)

            print(f"epoch {e}: train MSE {total / len(X):.4f} "
                  f"({time.perf_counter() - start_time:.1f} s)")
            
        return self

    def predict(self, X, M):
        self.eval()
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32),
                        torch.as_tensor(M, dtype=torch.bool))
        return pred.cpu().numpy()