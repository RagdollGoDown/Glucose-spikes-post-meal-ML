import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
import torch
from torch import nn

import time

from data import NB_SAMPLES, N_HORIZONS


def get_torch_device():
    """Use CUDA for PyTorch models when available, otherwise keep training on CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

    def __init__(self,d_model=64,num_heads=8, dropout=0.1, hidden_layer = 64):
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

    def fit(self, X, y, lr=1e-3, epochs=20, batch_size=256, val=None, early_stopping=None):
        # Loss is MSE as a placeholder, not yet validated (see decision log)
        # Optional early stopping: val = (X, y), see CombinedTransformerModel.fit
        if (val is None) != (early_stopping is None):
            raise ValueError("fit: val and early_stopping must be given together")
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        start_time = time.perf_counter()

        print(f"Start training")
        for e in range(epochs):
            self.train()   # every epoch: predict() below switches to eval mode
            order = torch.randperm(len(X), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx]), y[idx])
                loss.backward()
                optimizer.step()

            print(f"finished epoch {e} at {(time.perf_counter() - start_time) * 1000:.3f} ms")

            if early_stopping is not None:
                val_mse = float(((self.predict(*val[:1]) - val[1]) ** 2).mean())
                print(f"epoch {e}: validation MSE {val_mse:.4f}")
                if early_stopping.step(e, val_mse, self):
                    break

        if early_stopping is not None:
            early_stopping.restore(self)
        return self

    def predict(self, X):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device))
        return pred.cpu().numpy()

class MealTransformerModel(nn.Module):
    """Transformer model that only uses the meal history to predict the future curves"""

    def __init__(self, n_features, d_model=64,num_heads=8, dropout=0.1, hidden_layer = 64):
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

    def fit(self, X, M, y, lr=1e-3, epochs=20, batch_size=256, val=None, early_stopping=None):
        # Loss is MSE as a placeholder, not yet validated (see decision log)
        # Optional early stopping: val = (X, M, y), see CombinedTransformerModel.fit
        if (val is None) != (early_stopping is None):
            raise ValueError("fit: val and early_stopping must be given together")
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        M = torch.as_tensor(M, dtype=torch.bool, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        start_time = time.perf_counter()

        print(f"Start training")
        for e in range(epochs):
            self.train()   # every epoch: predict() below switches to eval mode
            order = torch.randperm(len(X), device=device)
            total = torch.zeros((), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx], M[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)

            print(f"epoch {e}: train MSE {total.item() / len(X):.4f} "
                  f"({time.perf_counter() - start_time:.1f} s)")

            if early_stopping is not None:
                val_mse = float(((self.predict(*val[:2]) - val[2]) ** 2).mean())
                print(f"epoch {e}: validation MSE {val_mse:.4f}")
                if early_stopping.step(e, val_mse, self):
                    break

        if early_stopping is not None:
            early_stopping.restore(self)
        return self

    def predict(self, X, M):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device),
                        torch.as_tensor(M, dtype=torch.bool, device=device))
        return pred.cpu().numpy()

class CombinedTransformerModel(nn.Module):
    """CGM history + meal tokens in ONE sequence: [meal tokens (<= 8), CGM tokens (48)].
    The prediction is read from token 0 (the current meal), which can attend to the whole CGM history."""

    def __init__(self, n_features, d_model=64, num_heads=8, dropout=0.1,
                 hidden_layer=128, n_layers=3):
        super().__init__()
        # CGM tokens: one glucose value + a learned position in the 48-step grid
        self.cgm_proj = nn.Linear(1, d_model)
        self.cgm_pos = nn.Embedding(NB_SAMPLES, d_model)

        # Meal tokens: nutrients + timing + current-meal flag
        self.meal_proj = nn.Linear(n_features, d_model)

        # Anchor -> meal gap, added to every meal token
        self.gap_proj = nn.Linear(1, d_model)

        # Modality embedding: 0 = meal token, 1 = CGM token
        self.modality = nn.Embedding(2, d_model)

        self.blocks = nn.ModuleList(
            [_Block(d_model, num_heads, dropout, hidden_layer) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_HORIZONS)

    def forward(self, glucose, tokens, pad_mask, gap):
        # glucose: (b, 48) normalised history
        # tokens:  (b, MAX_MEALS, F) normalised meal tokens
        # pad_mask: (b, MAX_MEALS), True = padding
        # gap: (b,) anchor -> meal gap in [0, 1]
        b = glucose.shape[0]
        device = glucose.device

        positions = torch.arange(NB_SAMPLES, device=device)
        cgm_modality = self.modality(torch.ones(1, dtype=torch.long, device=device))
        meal_modality = self.modality(torch.zeros(1, dtype=torch.long, device=device))

        cgm_tokens = self.cgm_proj(glucose.unsqueeze(-1)) + self.cgm_pos(positions) + cgm_modality
        meal_tokens = self.meal_proj(tokens) + self.gap_proj(gap.view(b, 1, 1)) + meal_modality

        # Meal tokens first
        x = torch.cat([meal_tokens, cgm_tokens], dim=1)

        # CGM tokens are never padding
        cgm_mask = torch.zeros(b, NB_SAMPLES, dtype=torch.bool, device=device)
        mask = torch.cat([pad_mask, cgm_mask], dim=1)

        for block in self.blocks:
            x = block(x, key_padding_mask=mask)

        # Read out from token 0 (the current meal), which is never masked
        return self.head(self.norm_out(x[:, 0]))                           # (b, 8)

    def fit(self, X, T, M, G, y, lr=1e-3, epochs=20, batch_size=256, val=None, early_stopping=None):
        # X: CGM history, T: meal tokens, M: pad mask, G: anchor gap, y: normalised target
        # Loss is MSE as a placeholder, same as the other Transformers
        # Optional early stopping: val = (X, T, M, G, y) arrays, y in the same space as the train y,
        # early_stopping = a NEW EarlyStopping; the weights of its best epoch are restored at the end
        if (val is None) != (early_stopping is None):
            raise ValueError("fit: val and early_stopping must be given together")
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        T = torch.as_tensor(T, dtype=torch.float32, device=device)
        M = torch.as_tensor(M, dtype=torch.bool, device=device)
        G = torch.as_tensor(G, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        start_time = time.perf_counter()

        print("Start training")
        for e in range(epochs):
            self.train()   # every epoch: predict() below switches to eval mode
            order = torch.randperm(len(X), device=device)
            total = torch.zeros((), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx], T[idx], M[idx], G[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)

            print(f"epoch {e}: train MSE {total.item() / len(X):.4f} "
                  f"({time.perf_counter() - start_time:.1f} s)")

            if early_stopping is not None:
                val_mse = float(((self.predict(*val[:4]) - val[4]) ** 2).mean())
                print(f"epoch {e}: validation MSE {val_mse:.4f}")
                if early_stopping.step(e, val_mse, self):
                    break

        if early_stopping is not None:
            early_stopping.restore(self)
        return self

    def predict(self, X, T, M, G):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device),
                        torch.as_tensor(T, dtype=torch.float32, device=device),
                        torch.as_tensor(M, dtype=torch.bool, device=device),
                        torch.as_tensor(G, dtype=torch.float32, device=device))
        return pred.cpu().numpy()


class CombinedIAUCTransformerModel(CombinedTransformerModel):
    """Direct iAUC variant: same architecture and training loop as CombinedTransformerModel,
    trained separately, with a head that outputs ONE value (standardised positive iAUC
    over 0-120 min) instead of the 8-point curve."""

    def __init__(self, n_features, d_model=32, num_heads=8, dropout=0.1,
                 hidden_layer=64, n_layers=2):
        super().__init__(n_features, d_model, num_heads, dropout, hidden_layer, n_layers)
        self.head = nn.Linear(d_model, 1)                                  # (b, 1)


class MLPModel(nn.Module):
    """Small feed-forward network (no attention) on the flattened inputs, as a baseline for the Transformers.
    Same target and same training loop as the Transformers, so only the architecture differs."""

    def __init__(self, n_inputs, hidden_1=96, hidden_2=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, N_HORIZONS),
        )

    def forward(self, x):
        # x: (batch, n_inputs) flattened inputs
        return self.net(x)                                      # (batch, 8)

    def fit(self, X, y, lr=1e-3, epochs=20, batch_size=256):
        # Same loop as the Transformers: Adam, MSE, fixed number of epochs
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.train()
        start_time = time.perf_counter()

        print("Start training")
        for e in range(epochs):
            order = torch.randperm(len(X), device=device)
            total = torch.zeros((), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)

            print(f"epoch {e}: train MSE {total.item() / len(X):.4f} "
                  f"({time.perf_counter() - start_time:.1f} s)")

        return self

    def predict(self, X):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device))
        return pred.cpu().numpy()


def count_parameters(model):
    """Number of trainable parameters, to check that the models being compared have a similar size."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class _Block(nn.Module):
    """Pre-norm Transformer block: LayerNorm -> MHA -> skip, then LayerNorm -> MLP -> skip.
    the layers are a loop"""
    def __init__(self, d_model, num_heads, dropout, hidden_layer):
        super().__init__()
        self.norm_1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)
        self.norm_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, d_model),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.norm_1(x)
        x = x + self.mha(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.mlp(self.norm_2(x))


class CombinedTransformerImproveModel(nn.Module):
    """CGM history + meal tokens in ONE sequence: [meal tokens (<= 8), CGM tokens (48)].
    The prediction is read from token 0 (the current meal), which can attend to the whole CGM history."""

    def __init__(self, n_features, d_model=32, num_heads=8, dropout=0.1,
                 hidden_layer=64, n_layers=2, head_type='linear'):
        super().__init__()
        # CGM tokens: one glucose value + a learned position in the 48-step grid
        self.cgm_proj = nn.Linear(1, d_model)
        self.cgm_pos = nn.Embedding(NB_SAMPLES, d_model)

        # Meal tokens: nutrients + timing + current-meal flag
        self.meal_proj = nn.Linear(n_features, d_model)

        # Anchor -> meal gap, added to every meal token
        self.gap_proj = nn.Linear(1, d_model)

        # Modality embedding: 0 = meal token, 1 = CGM token
        self.modality = nn.Embedding(2, d_model)

        self.blocks = nn.ModuleList(
            [_Block(d_model, num_heads, dropout, hidden_layer) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head = _Head(d_model, hidden_layer, dropout, head_type)

    def forward(self, glucose, tokens, pad_mask, gap):
        # glucose: (b, 48) normalised history
        # tokens:  (b, MAX_MEALS, F) normalised meal tokens
        # pad_mask: (b, MAX_MEALS), True = padding
        # gap: (b,) anchor -> meal gap in [0, 1]
        b = glucose.shape[0]
        device = glucose.device

        positions = torch.arange(NB_SAMPLES, device=device)
        cgm_modality = self.modality(torch.ones(1, dtype=torch.long, device=device))
        meal_modality = self.modality(torch.zeros(1, dtype=torch.long, device=device))

        cgm_tokens = self.cgm_proj(glucose.unsqueeze(-1)) + self.cgm_pos(positions) + cgm_modality
        meal_tokens = self.meal_proj(tokens) + self.gap_proj(gap.view(b, 1, 1)) + meal_modality

        # Meal tokens first
        x = torch.cat([meal_tokens, cgm_tokens], dim=1)

        # CGM tokens are never padding
        cgm_mask = torch.zeros(b, NB_SAMPLES, dtype=torch.bool, device=device)
        mask = torch.cat([pad_mask, cgm_mask], dim=1)

        for block in self.blocks:
            x = block(x, key_padding_mask=mask)

        # Read out from token 0 (the current meal), which is never masked
        return self.head(self.norm_out(x[:, 0]))                           # (b, 8)

    def fit(self, X, T, M, G, y, lr=1e-3, epochs=20, batch_size=256, val=None, early_stopping=None):
        # X: CGM history, T: meal tokens, M: pad mask, G: anchor gap, y: normalised target
        # Loss is MSE as a placeholder, same as the other Transformers
        # Optional early stopping: val = (X, T, M, G, y) arrays, y in the same space as the train y,
        # early_stopping = a NEW EarlyStopping; the weights of its best epoch are restored at the end
        if (val is None) != (early_stopping is None):
            raise ValueError("fit: val and early_stopping must be given together")
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        T = torch.as_tensor(T, dtype=torch.float32, device=device)
        M = torch.as_tensor(M, dtype=torch.bool, device=device)
        G = torch.as_tensor(G, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        start_time = time.perf_counter()

        print("Start training")
        for e in range(epochs):
            self.train()   # every epoch: predict() below switches to eval mode
            order = torch.randperm(len(X), device=device)
            total = torch.zeros((), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx], T[idx], M[idx], G[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)

            print(f"epoch {e}: train MSE {total.item() / len(X):.4f} "
                    f"({time.perf_counter() - start_time:.1f} s)")

            if early_stopping is not None:
                val_mse = float(((self.predict(*val[:4]) - val[4]) ** 2).mean())
                print(f"epoch {e}: validation MSE {val_mse:.4f}")
                if early_stopping.step(e, val_mse, self):
                    break

        if early_stopping is not None:
            early_stopping.restore(self)
        return self

    def predict(self, X, T, M, G):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device),
                        torch.as_tensor(T, dtype=torch.float32, device=device),
                        torch.as_tensor(M, dtype=torch.bool, device=device),
                        torch.as_tensor(G, dtype=torch.float32, device=device))
        return pred.cpu().numpy()


class _Head(nn.Module):
    """Couche de sortie vers les horizons.
    'linear'     : un seul Linear (comportement actuel)
    'mlp'        : Linear -> GELU -> Dropout -> Linear
    'cumulative' : même MLP, mais ses sorties sont des incréments entre horizons,
                   cumulés par une somme (courbe plus régulière)"""

    def __init__(self, d_in, hidden_layer, dropout, head_type='linear', n_out=N_HORIZONS):
        super().__init__()
        if head_type not in ('linear', 'mlp', 'cumulative'):
            raise ValueError(f"head_type must be 'linear', 'mlp' or 'cumulative', got {head_type!r}")
        self.cumulative = head_type == 'cumulative'
        if head_type == 'linear':
            self.net = nn.Linear(d_in, n_out)
        else:
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden_layer), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_layer, n_out))

    def forward(self, x):
        out = self.net(x)
        return torch.cumsum(out, dim=-1) if self.cumulative else out

class CombinedMetaTransformerModel(CombinedTransformerModel):
    """CombinedTransformerModel + one PERSON token built from the participant metadata.
    Sequence: [meal tokens (<= 8), CGM tokens (48), person token (1)]; read out from token 0 (current meal)."""

    def __init__(self, n_features, n_meta, d_model=64, num_heads=8, dropout=0.1,
                 hidden_layer=128, n_layers=3):
        super().__init__(n_features, d_model, num_heads, dropout, hidden_layer, n_layers)
        # Person token: metadata vector -> d_model
        self.meta_proj = nn.Linear(n_meta, d_model)
        # Modality embedding now has 3 types: 0 = meal token, 1 = CGM token, 2 = person token
        self.modality = nn.Embedding(3, d_model)

    def forward(self, glucose, tokens, pad_mask, gap, meta):
        # glucose: (b, 48), tokens: (b, MAX_MEALS, F), pad_mask: (b, MAX_MEALS) True = padding,
        # gap: (b,), meta: (b, n_meta) standardised participant metadata
        b = glucose.shape[0]
        device = glucose.device

        positions = torch.arange(NB_SAMPLES, device=device)
        meal_modality = self.modality(torch.zeros(1, dtype=torch.long, device=device))
        cgm_modality = self.modality(torch.ones(1, dtype=torch.long, device=device))
        person_modality = self.modality(torch.full((1,), 2, dtype=torch.long, device=device))

        cgm_tokens = self.cgm_proj(glucose.unsqueeze(-1)) + self.cgm_pos(positions) + cgm_modality
        meal_tokens = self.meal_proj(tokens) + self.gap_proj(gap.view(b, 1, 1)) + meal_modality
        person_token = (self.meta_proj(meta) + person_modality).unsqueeze(1)      # (b, 1, d)

        x = torch.cat([meal_tokens, cgm_tokens, person_token], dim=1)

        # Only padded meal slots are masked; CGM and person tokens are always real
        never_masked = torch.zeros(b, NB_SAMPLES + 1, dtype=torch.bool, device=device)
        mask = torch.cat([pad_mask, never_masked], dim=1)

        for block in self.blocks:
            x = block(x, key_padding_mask=mask)

        return self.head(self.norm_out(x[:, 0]))                                   # (b, 8)

    def fit(self, X, T, M, G, P, y, lr=1e-3, epochs=20, batch_size=256, val=None, early_stopping=None):
        # Same loop as CombinedTransformerModel.fit, with P = participant metadata as fifth input.
        # Optional early stopping: val = (X, T, M, G, P, y)
        if (val is None) != (early_stopping is None):
            raise ValueError("fit: val and early_stopping must be given together")
        device = get_torch_device()
        self.to(device)
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        T = torch.as_tensor(T, dtype=torch.float32, device=device)
        M = torch.as_tensor(M, dtype=torch.bool, device=device)
        G = torch.as_tensor(G, dtype=torch.float32, device=device)
        P = torch.as_tensor(P, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        start_time = time.perf_counter()

        print("Start training")
        for e in range(epochs):
            self.train()   # every epoch: predict() below switches to eval mode
            order = torch.randperm(len(X), device=device)
            total = torch.zeros((), device=device)
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self(X[idx], T[idx], M[idx], G[idx], P[idx]), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)

            print(f"epoch {e}: train MSE {total.item() / len(X):.4f} "
                  f"({time.perf_counter() - start_time:.1f} s)")

            if early_stopping is not None:
                val_mse = float(((self.predict(*val[:5]) - val[5]) ** 2).mean())
                print(f"epoch {e}: validation MSE {val_mse:.4f}")
                if early_stopping.step(e, val_mse, self):
                    break

        if early_stopping is not None:
            early_stopping.restore(self)
        return self

    def predict(self, X, T, M, G, P):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            pred = self(torch.as_tensor(X, dtype=torch.float32, device=device),
                        torch.as_tensor(T, dtype=torch.float32, device=device),
                        torch.as_tensor(M, dtype=torch.bool, device=device),
                        torch.as_tensor(G, dtype=torch.float32, device=device),
                        torch.as_tensor(P, dtype=torch.float32, device=device))
        return pred.cpu().numpy()