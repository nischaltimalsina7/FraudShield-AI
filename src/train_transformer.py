"""
FraudShield AI - Deep Learning Model: Transformer Encoder classifier

A "tabular Transformer" (FT-Transformer style):
    1. every feature of a transaction becomes a TOKEN (a vector of D_MODEL numbers)
    2. a [CLS] summary token is added
    3. Transformer encoder layers let every token "attend" to every other token,
       which is how the model learns feature COMBINATIONS
    4. the [CLS] token goes to a small classifier layer -> fraud probability

Same structure as the other model files:
    load_split() -> prepare features -> train (tune on val) -> evaluate() -> save


"""

import copy
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

from Prepare_data.evaluate import evaluate
from Prepare_data.prepare_data import load_split

MODEL_NAME = "transformer"
MODEL_DIR = Path("models")
SEED = 42

# ---------------------------------------------------------------------------
# Training data size
# ---------------------------------------------------------------------------
# Keep ALL training fraud + this many random normal transactions.
# (7.2M rows per epoch is too slow; fewer normal rows also helps with imbalance.)
NORMAL_ROWS = 1_500_000

# ---------------------------------------------------------------------------
# Settings to try (each dict = one full training run). Best on validation wins.
# Any key in BASE_PARAMS can be overridden in a grid row.
# ---------------------------------------------------------------------------
PARAM_GRID = [
    {},                                   # control = BASE_PARAMS as they are
    # {"dropout": 0.2},
    # {"d_model": 64, "n_heads": 8},
    # {"pos_weight": 5.0},
]

BASE_PARAMS = {
    # model size
    "d_model": 32,          # size of each token's vector
    "n_layers": 2,          # encoder layers stacked
    "n_heads": 4,           # attention "viewpoints" (must divide d_model)
    "ff_mult": 2,           # feedforward size = ff_mult * d_model
    "dropout": 0.1,         # main overfitting control
    # training
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 2048,
    "epochs": 15,           # maximum passes through the training data
    "patience": 3,          # stop after this many epochs without val PR-AUC improving
    "pos_weight": 1.0,      # like class_weight: how much each fraud case counts
}


# ---------------------------------------------------------------------------
# Step 0: Reproducibility + device
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")          # Colab GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")           # Apple GPU
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, meta_val = load_split("val")
    X_test, y_test, meta_test = load_split("test")

    # All fraud + a random sample of normal transactions
    fraud_idx = y_train.index[y_train == 1]
    normal_idx = y_train.index[y_train == 0]
    if len(normal_idx) > NORMAL_ROWS:
        normal_idx = normal_idx.to_series().sample(n=NORMAL_ROWS, random_state=SEED).index
    keep = fraud_idx.union(normal_idx)
    X_train, y_train = X_train.loc[keep], y_train.loc[keep]

    print(f"train subset: {len(X_train):,} rows, {y_train.sum():,} fraud "
          f"(normal : fraud = {(y_train == 0).sum() / y_train.sum():.0f} : 1)")
    return X_train, y_train, X_val, y_val, meta_val, X_test, y_test, meta_test


# ---------------------------------------------------------------------------
# Step 2: Model-specific preparation -> numbers the network can use
# ---------------------------------------------------------------------------
class Preprocessor:
    """Numeric: quantile-transform to a bell curve (fit on TRAIN only).
       Neural networks learn badly from huge, skewed values like amount or
       seconds_since_last_txn; this squashes every feature into a similar range.
    Categorical: turn each category into an integer id for an embedding lookup.
       prepare_data.py already gave all splits the same category list."""

    def fit(self, X):
        self.numeric_cols = X.select_dtypes(exclude="category").columns.tolist()
        self.categorical_cols = X.select_dtypes(include="category").columns.tolist()
        self.quantile = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=SEED
        ).fit(X[self.numeric_cols].astype("float32"))
        # +1 because id 0 is reserved for missing / unknown
        self.cardinalities = [len(X[c].cat.categories) + 1 for c in self.categorical_cols]
        return self

    def transform(self, X):
        x_num = self.quantile.transform(X[self.numeric_cols].astype("float32")).astype("float32")
        x_cat = np.stack([X[c].cat.codes.to_numpy() + 1 for c in self.categorical_cols], axis=1)
        return torch.from_numpy(x_num), torch.from_numpy(x_cat.astype("int64"))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class TabularTransformer(nn.Module):
    def __init__(self, n_numeric, cardinalities, d_model, n_layers, n_heads, ff_mult, dropout):
        super().__init__()
        # Numeric token = value * (learned vector) + (learned vector), one pair per feature
        self.num_weight = nn.Parameter(torch.randn(n_numeric, d_model) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(n_numeric, d_model))
        # Categorical token = learned vector for that category (a lookup table per column)
        self.cat_embeddings = nn.ModuleList([nn.Embedding(card, d_model) for card in cardinalities])
        # [CLS] summary token
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_mult * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        # Classifier head (the "outer layer"): [CLS] summary -> one number (logit)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x_num, x_cat):
        num_tokens = x_num.unsqueeze(-1) * self.num_weight + self.num_bias          # (batch, n_num, d)
        cat_tokens = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1)
        cls = self.cls.expand(x_num.shape[0], -1, -1)                                # (batch, 1, d)
        tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)                     # (batch, 1+n_num+n_cat, d)
        encoded = self.encoder(tokens)                                               # attention happens here
        return self.head(encoded[:, 0]).squeeze(-1)                                  # use the [CLS] token


# ---------------------------------------------------------------------------
# Step 3: Train + tune on validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(model, x_num, x_cat, device, batch_size=8192):
    model.eval()
    probs = []
    for i in range(0, len(x_num), batch_size):
        logits = model(x_num[i:i + batch_size].to(device), x_cat[i:i + batch_size].to(device))
        probs.append(torch.sigmoid(logits).float().cpu())
    return torch.cat(probs).numpy()


def train_one(params, data, cardinalities, device):
    x_num_tr, x_cat_tr, y_tr, x_num_val, x_cat_val, y_val = data
    set_seed(SEED)

    model = TabularTransformer(
        n_numeric=x_num_tr.shape[1], cardinalities=cardinalities,
        d_model=params["d_model"], n_layers=params["n_layers"], n_heads=params["n_heads"],
        ff_mult=params["ff_mult"], dropout=params["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(params["pos_weight"], device=device))

    best_score, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    n = len(y_tr)
    for epoch in range(1, params["epochs"] + 1):
        start = time.time()
        model.train()
        order = torch.randperm(n)              # shuffle every epoch
        total_loss = 0.0
        for i in range(0, n, params["batch_size"]):
            idx = order[i:i + params["batch_size"]]
            logits = model(x_num_tr[idx].to(device), x_cat_tr[idx].to(device))
            loss = loss_fn(logits, y_tr[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # prevents unstable jumps
            optimizer.step()
            total_loss += loss.item() * len(idx)

        val_score = average_precision_score(y_val, predict_proba(model, x_num_val, x_cat_val, device))
        print(f"    epoch {epoch:>2}  train loss {total_loss / n:.4f}  "
              f"val PR-AUC {val_score:.4f}  ({time.time() - start:.0f}s)")

        if np.isnan(total_loss):
            print("    loss is NaN -> learning_rate too high, stopping")
            break
        if val_score > best_score:                              # early stopping on val PR-AUC
            best_score, best_epoch, bad_epochs = val_score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= params["patience"]:
                break

    model.load_state_dict(best_state)
    return model, best_score, best_epoch


def train_and_tune(data, cardinalities, device):
    best = None
    for grid_row in PARAM_GRID:
        params = {**BASE_PARAMS, **grid_row}
        print(f"  settings: {grid_row or 'BASE_PARAMS'}")
        model, score, epoch = train_one(params, data, cardinalities, device)
        print(f"  -> best epoch {epoch}, validation PR-AUC = {score:.4f}\n")
        if best is None or score > best[1]:
            best = (model, score, params)
    print(f"Best: {best[2]}")
    return best[0], best[2]


# ---------------------------------------------------------------------------
# Step 4 + 5: Score and save
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    device = get_device()
    print(f"device: {device}")

    print("Loading splits...")
    X_train, y_train, X_val, y_val, meta_val, X_test, y_test, meta_test = load_data()

    print("Preparing features...")
    prep = Preprocessor().fit(X_train)
    x_num_tr, x_cat_tr = prep.transform(X_train)
    x_num_val, x_cat_val = prep.transform(X_val)
    x_num_te, x_cat_te = prep.transform(X_test)
    y_tr = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    print(f"{len(prep.numeric_cols)} numeric + {len(prep.categorical_cols)} categorical tokens + 1 [CLS]")
    del X_train

    print("Training and tuning...")
    data = (x_num_tr, x_cat_tr, y_tr, x_num_val, x_cat_val, y_val)
    model, params = train_and_tune(data, prep.cardinalities, device)

    evaluate(MODEL_NAME, "val", y_val, predict_proba(model, x_num_val, x_cat_val, device), meta_val)
    evaluate(MODEL_NAME, "test", y_test, predict_proba(model, x_num_te, x_cat_te, device), meta_test)

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "params": params,
                "n_numeric": len(prep.numeric_cols), "cardinalities": prep.cardinalities},
               MODEL_DIR / f"{MODEL_NAME}.pt")
    # Save the preprocessing pieces as a plain dict (so simulate.py can load them
    # without needing this file's Preprocessor class)
    joblib.dump({"quantile": prep.quantile, "numeric_cols": prep.numeric_cols,
                 "categorical_cols": prep.categorical_cols}, MODEL_DIR / f"{MODEL_NAME}_preprocessor.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.pt (+ _preprocessor.joblib)")


if __name__ == "__main__":
    main()
