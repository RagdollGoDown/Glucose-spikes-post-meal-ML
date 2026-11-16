"""Train a model on the Cohort B train split.

Run from the repo root:  python -m src.train --epochs 10
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.data import HISTORY_STEPS, HORIZONS_MIN, fit_scaler, load_examples, subset, transform
from src.models import GlucoseTransformer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/transformer.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    d = load_examples(("train", "validation"))
    train, val = subset(d, d["split"] == "train"), subset(d, d["split"] == "validation")
    print(f"examples: train={len(train['split'])} validation={len(val['split'])}")

    scaler = fit_scaler(train)                       # statistics from train only
    H, M, Y = map(torch.from_numpy, transform(train, scaler))
    Hv, Mv, Yv = map(torch.from_numpy, transform(val, scaler))

    model = GlucoseTransformer(M.shape[1], len(HORIZONS_MIN), HISTORY_STEPS)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b in torch.randperm(len(H)).split(args.batch_size):
            loss = torch.nn.functional.mse_loss(model(H[b], M[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            rmse = ((model(Hv, Mv) - Yv) ** 2).mean().sqrt().item() * scaler["y"]
        print(f"epoch {epoch:3d}  train_loss {loss.item():.4f}  val_rmse {rmse:.3f} mmol/L")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "scaler": scaler}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
