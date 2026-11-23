"""Load transformer_data, clean it, and build meal windows and targets.

One example per food record: 12 h of CGM ending at the last reading at or
before the meal (15-min grid), the meal's nutrients, and glucose at
+15 ... +120 min after the meal time.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "transformer_data"
STEP_S = 900                    # 15-min history grid
HISTORY_STEPS = 48              # 12 h
HORIZONS_MIN = [15, 30, 45, 60, 75, 90, 105, 120]
MAX_GAP_S = 600                 # a real CGM reading must lie within 10 min of each grid point
MAX_ANCHOR_AGE_S = 1200         # last pre-meal reading must be at most 20 min before the meal
NUTRIENTS = ["energy_kcal_eaten", "carb_eaten", "fat_eaten", "protein_eaten",
             "fiber_eaten", "sugar_eaten", "alcohol_eaten", "sodium_eaten"]


def load_examples(splits=("train", "validation"), data_dir=DATA_DIR):
    glucose = pd.read_csv(data_dir / "glucose.csv", keep_default_na=False,
                          usecols=["participant_id", "time_s", "glucose_mmol_L"])
    glucose["glucose_mmol_L"] = pd.to_numeric(glucose["glucose_mmol_L"], errors="coerce")
    glucose = glucose.dropna().sort_values("time_s")

    food = pd.read_csv(data_dir / "food.csv", keep_default_na=False,
                       usecols=["participant_id", "meal_time_s"] + NUTRIENTS)
    food = food.apply(lambda c: c if c.name == "participant_id" else pd.to_numeric(c, errors="coerce"))
    food = food.dropna(subset=["meal_time_s"]).fillna(0.0)
    meta = pd.read_csv(data_dir / "metadata.csv", usecols=["participant_id", "split"])
    food = food.merge(meta, on="participant_id", validate="many_to_one")
    food = food[food["split"].isin(splits)]

    series = {pid: (g["time_s"].to_numpy(float), g["glucose_mmol_L"].to_numpy(float))
              for pid, g in glucose.groupby("participant_id")}
    hist_off = -STEP_S * np.arange(HISTORY_STEPS)[::-1]
    target_off = np.array(HORIZONS_MIN) * 60.0

    out = {"history": [], "meal": [], "target": [], "split": []}
    for row in food.itertuples(index=False):
        if row.participant_id not in series:
            continue
        t, y = series[row.participant_id]
        # History ends at the last reading at/before the meal: no post-meal glucose leaks in.
        i = np.searchsorted(t, row.meal_time_s, side="right") - 1
        if i < 0 or row.meal_time_s - t[i] > MAX_ANCHOR_AGE_S:
            continue
        needed = np.concatenate([t[i] + hist_off, row.meal_time_s + target_off])
        if needed[0] < t[0] or needed[-1] > t[-1]:
            continue
        idx = np.clip(np.searchsorted(t, needed), 1, len(t) - 1)
        if np.minimum(t[idx] - needed, needed - t[idx - 1]).max() > MAX_GAP_S:
            continue
        values = np.interp(needed, t, y)
        out["history"].append(values[:HISTORY_STEPS])
        out["target"].append(values[HISTORY_STEPS:])
        out["meal"].append([getattr(row, c) for c in NUTRIENTS])
        out["split"].append(row.split)
    return {k: np.asarray(v, dtype=None if k == "split" else np.float32) for k, v in out.items()}


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def _relative(d):
    """Express glucose relative to the last pre-meal reading; log-scale nutrients."""
    anchor = d["history"][:, -1:]
    return d["history"] - anchor, d["target"] - anchor, np.log1p(np.clip(d["meal"], 0, None)), anchor


def fit_scaler(train):
    hist, y, meal, anchor = _relative(train)
    return {"h": float(hist.std()), "y": float(y.std()),
            "m_mean": meal.mean(0).tolist(), "m_std": (meal.std(0) + 1e-6).tolist(),
            "a_mean": float(anchor.mean()), "a_std": float(anchor.std())}


def transform(d, s):
    """Return scaled (history, meal features, target deltas). Multiply targets by s['y'] for mmol/L."""
    hist, y, meal, anchor = _relative(d)
    meal = np.concatenate([(meal - np.array(s["m_mean"])) / np.array(s["m_std"]),
                           (anchor - s["a_mean"]) / s["a_std"]], axis=1)
    return (hist / s["h"]).astype(np.float32), meal.astype(np.float32), (y / s["y"]).astype(np.float32)
