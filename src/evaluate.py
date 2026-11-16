"""Evaluate on Cohort B validation (and frozen Cohort C transfer).

Run from the repo root:
  python -m src.evaluate                                  # B validation
  python -m src.evaluate --split exploratory_transfer     # Cohort C, only once the pipeline is frozen
"""
import argparse

import numpy as np
import torch

from src.data import HISTORY_STEPS, HORIZONS_MIN, load_examples, subset, transform
from src.models import GlucoseTransformer, fit_ridge, persistence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation", choices=["validation", "exploratory_transfer"])
    p.add_argument("--checkpoint", default="results/transformer.pt")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint)
    scaler = ckpt["scaler"]
    d = load_examples(("train", args.split))
    train, test = subset(d, d["split"] == "train"), subset(d, d["split"] == args.split)
    H, M, Y = transform(train, scaler)
    Ht, Mt, Yt = transform(test, scaler)

    model = GlucoseTransformer(Mt.shape[1], len(HORIZONS_MIN), HISTORY_STEPS)
    model.load_state_dict(ckpt["state"])
    model.eval()
    with torch.no_grad():
        transformer_pred = model(torch.from_numpy(Ht), torch.from_numpy(Mt)).numpy()

    preds = {
        "persistence": persistence(len(Yt), len(HORIZONS_MIN)),
        "ridge": fit_ridge(H, M, Y).predict(np.hstack([Ht, Mt])),
        "transformer": transformer_pred,
    }
    rmse = {name: np.sqrt(((p - Yt) ** 2).mean(0)) * scaler["y"] for name, p in preds.items()}

    print(f"{args.split}: {len(Yt)} meals, RMSE in mmol/L")
    print("horizon " + "".join(f"{name:>13}" for name in rmse))
    for i, h in enumerate(HORIZONS_MIN):
        print(f"+{h:3d}min " + "".join(f"{r[i]:13.3f}" for r in rmse.values()))
    print("mean    " + "".join(f"{r.mean():13.3f}" for r in rmse.values()))


if __name__ == "__main__":
    main()
