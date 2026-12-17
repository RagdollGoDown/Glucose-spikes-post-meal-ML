from data import (
    load_data, windows_to_arrays, extract_normalisation_stats,
    normalize, denormalize,
    meals_to_tokens, extract_token_stats, normalize_tokens,
    meal_participants, positive_iauc, anchor_gaps, stop_mask,
    build_metadata_features,
)
from early_stopping import EarlyStopping
from models import (
    PersistenceModel, MeanModel, RidgeRegressionModel, GradientBoostingModel,
    CGMHistTransformerModel, MealTransformerModel, CombinedTransformerModel,
    CombinedMetaTransformerModel,
    CombinedIAUCTransformerModel, MLPModel, count_parameters, get_torch_device
)
from evaluate import report_curve, report_iauc, compare_curves
import os
import subprocess
import time
import torch
import numpy as np

# Data folder at the repository root, whatever the working directory
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "transformer_data")
SEED = 42


def set_seed():
    """Reseed before each model, so its result does not depend on which other models ran first."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)


# ====================================================================== data preparation

def prepare_data(data_dir=DATA_DIR):
    """
    Load the data and build every input/target used by the models.
    All normalisation statistics come from the training split only.
    """
    train_meals, validation_meals, food_windows = load_data(
        f"{data_dir}/glucose.csv",
        f"{data_dir}/food.csv",
        f"{data_dir}/metadata.csv",
    )
    print(f"train participants: {len(train_meals)}, validation participants: {len(validation_meals)}")
    print(f"food windows: {len(food_windows)}")

    # CGM history and absolute targets (mmol/L)
    train_meal_ids, train_X, train_y = windows_to_arrays(food_windows, 'train')
    print(f"train: {len(train_meal_ids)} meals, history {train_X.shape}, target {train_y.shape}")
    validation_meal_ids, validation_X, validation_y = windows_to_arrays(food_windows, 'validation')
    print(f"validation: {len(validation_meal_ids)} meals, history {validation_X.shape}, target {validation_y.shape}")
    validation_pids = meal_participants(food_windows, validation_meal_ids)
    train_pids = meal_participants(food_windows, train_meal_ids)

    # Participant metadata: one vector per meal (its participant's), stats from training participants only
    meta_by_pid, meta_names = build_metadata_features(f"{data_dir}/metadata.csv", train_pids)
    train_meta = np.stack([meta_by_pid[p] for p in train_pids])
    validation_meta = np.stack([meta_by_pid[p] for p in validation_pids])
    print(f"metadata features ({len(meta_names)}): {meta_names}")

    # Meal tokens for the same meals, in the same order.
    # Prior meals come from the dicts of ALL meals of that split, valid anchor or not.
    train_tok, train_mask, _ = meals_to_tokens(food_windows, train_meal_ids, train_meals)
    validation_tok, validation_mask, validation_meal_in_target = meals_to_tokens(
        food_windows, validation_meal_ids, validation_meals)
    print(f"meal tokens: train {train_tok.shape}, validation {validation_tok.shape}")
    print(f"validation meals followed by another meal within 2 h: {validation_meal_in_target.mean():.1%}")

    # Pre-meal baseline = last history value (anchor reading, past-only)
    train_baseline, validation_baseline = train_X[:, -1], validation_X[:, -1]

    # Food models predict the glucose CHANGE from the baseline; the baseline is added back
    # before evaluation, so every model is scored on absolute glucose
    train_dy = train_y - train_baseline[:, None]

    # Secondary target: positive iAUC over 0-120 min, mmol*h/L
    train_iauc = positive_iauc(train_y, train_baseline)
    validation_iauc = positive_iauc(validation_y, validation_baseline)
    print(f"observed positive iAUC (mmol*h/L): train mean {train_iauc.mean():.3f}, "
          f"validation mean {validation_iauc.mean():.3f}")

    # We normalize by the training data as doing it by validation data is a leakage
    train_mean, train_std = extract_normalisation_stats(train_X, train_y)
    print(f"normalisation stats (train, mmol/L): mean {train_mean:.4f}, std {train_std:.4f}")

    # Anchor -> meal gap, already in [0, 1], so no normalisation statistics are needed
    train_gap = anchor_gaps(food_windows, train_meal_ids)
    validation_gap = anchor_gaps(food_windows, validation_meal_ids)

    # Change targets get their own stats, per horizon: the spread grows with the horizon
    dy_mean, dy_std = train_dy.mean(axis=0), train_dy.std(axis=0)
    iauc_mean, iauc_std = train_iauc.mean(), train_iauc.std()

    # log1p(iAUC) removes most of the right skew (skew 1.77 -> 0.56 on train); zeros stay 0
    train_log_iauc = np.log1p(train_iauc)
    log_iauc_mean, log_iauc_std = train_log_iauc.mean(), train_log_iauc.std()

    tok_mean, tok_std = extract_token_stats(train_tok, train_mask)
    train_tokn = normalize_tokens(train_tok, train_mask, tok_mean, tok_std)
    validation_tokn = normalize_tokens(validation_tok, validation_mask, tok_mean, tok_std)

    return {
        # CGM inputs + absolute targets
        'train_X': normalize(train_X, train_mean, train_std),
        'validation_X': normalize(validation_X, train_mean, train_std),
        'train_y': normalize(train_y, train_mean, train_std),
        'y_mean': train_mean, 'y_std': train_std,

        # Meal inputs + change targets
        'train_tok': train_tokn, 'train_mask': train_mask,
        'validation_tok': validation_tokn, 'validation_mask': validation_mask,
        'train_dy': normalize(train_dy, dy_mean, dy_std),
        'dy_mean': dy_mean, 'dy_std': dy_std,

        # Direct iAUC target, as a column so every model gets a 2-D target
        'train_iauc': normalize(train_iauc, iauc_mean, iauc_std)[:, None],
        'iauc_mean': iauc_mean, 'iauc_std': iauc_std,
        'train_log_iauc': normalize(train_log_iauc, log_iauc_mean, log_iauc_std)[:, None],
        'log_iauc_mean': log_iauc_mean, 'log_iauc_std': log_iauc_std,

        'train_gap': train_gap, 'validation_gap': validation_gap,

        # Participant metadata, aligned with the train / validation arrays
        'train_meta': train_meta, 'validation_meta': validation_meta,
        'meta_names': meta_names,

        # Participant of each train meal (same order as the train arrays), for participant-level splits
        'train_pids': train_pids,

        # Validation ground truth and evaluation info (mmol/L, mmol*h/L)
        'validation_y': validation_y,
        'validation_baseline': validation_baseline,
        'validation_iauc': validation_iauc,
        'validation_pids': validation_pids,
        'validation_meal_in_target': validation_meal_in_target,
    }


# ====================================================================== shared fit/predict step

def fit_predict(name, model, train_inputs, train_target, validation_inputs, **fit_kwargs):
    """Fit on normalised train data and return normalised validation predictions."""
    print(f"--------------------------------------------------------------------{name}")
    set_seed()
    if isinstance(model, torch.nn.Module):
        device = get_torch_device()
        device_name = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
        print(f"{name} training device: {device}{device_name}")
        print(f"{name} trainable parameters: {count_parameters(model)}")

    training_start = time.perf_counter()

    model.fit(*train_inputs, train_target, **fit_kwargs)

    prediction_start = time.perf_counter()
    pred_normalized = model.predict(*validation_inputs)

    prediction_end = time.perf_counter()
    print(f"{name} train time: {(prediction_start - training_start) * 1000:.3f} ms, "
          f"prediction time: {(prediction_end - prediction_start) * 1000:.3f} ms")
    return pred_normalized


def evaluate_curve(name, pred, d):
    """Curve metrics, then positive iAUC computed from the predicted curve with the same rules as observed."""
    report_curve(name, pred, d['validation_y'], d['validation_pids'], d['validation_meal_in_target'])
    pred_iauc = positive_iauc(pred, d['validation_baseline'])
    report_iauc(f"{name} (curve-derived)", pred_iauc, d['validation_iauc'], d['validation_pids'])
    return pred


def _flat_tokens(tok):
    """(n, MAX_MEALS, F) -> (n, MAX_MEALS * F) for the non-sequence food baselines."""
    return tok.reshape(len(tok), -1)


def _flat_combined(X, tok, gap):
    """CGM history + flattened meal tokens + gap -> one horizontal 2-D matrix for ridge / boosting."""
    return np.hstack([X, tok.reshape(len(tok), -1), gap[:, None]])

def _combined_meta_inputs(d, split):
    """Flat combined features + participant metadata, for 'train' or 'validation'."""
    return (np.hstack([
        _flat_combined(d[f'{split}_X'], d[f'{split}_tok'], d[f'{split}_gap']),
        d[f'{split}_meta'],
    ]),)

def _combined_inputs(d, split):
    """Flat combined features for 'train' or 'validation'."""
    return (_flat_combined(d[f'{split}_X'], d[f'{split}_tok'], d[f'{split}_gap']),)


def _run_cgm(name, model, d, train_inputs=None, train_target=None, fit_kwargs=None):
    """CGM-only curve models: 48-step history -> absolute glucose.
    train_inputs / train_target default to all train meals; pass subsets together."""
    if train_inputs is None:
        train_inputs, train_target = (d['train_X'],), d['train_y']
    pred = fit_predict(name, model, train_inputs, train_target, (d['validation_X'],), **(fit_kwargs or {}))
    return evaluate_curve(name, denormalize(pred, d['y_mean'], d['y_std']), d)


def _run_food(name, model, d, train_inputs, validation_inputs, fit_kwargs=None, train_target=None):
    """Food-only curve models: predict the change, add the baseline back -> absolute glucose.
    train_target defaults to all of d['train_dy']; pass a subset when train_inputs are a subset."""
    if train_target is None:
        train_target = d['train_dy']
    pred = fit_predict(name, model, train_inputs, train_target, validation_inputs, **(fit_kwargs or {}))
    pred = d['validation_baseline'][:, None] + denormalize(pred, d['dy_mean'], d['dy_std'])
    return evaluate_curve(name, pred, d)


def _early_stopping_split(d, train_inputs, train_target, stop_ratio, stop_kwargs=None):
    """
    Hold out a share stop_ratio of the train PARTICIPANTS (all their meals) as an early-stopping set.

    train_inputs: tuple of arrays aligned with the train meals; train_target: the model's own
    (normalised) target, so the stopping loss is in the same space as the training loss.
    Returns (train_inputs, train_target, extra fit kwargs): the inputs and target without the
    held-out meals, plus {'val': ..., 'early_stopping': EarlyStopping(**stop_kwargs)} for fit.
    With stop_ratio=None everything is returned unchanged with no extra fit kwargs.
    """
    if stop_ratio is None:
        return train_inputs, train_target, {}
    m = stop_mask(d['train_pids'], stop_ratio, seed=SEED)
    print(f"early-stopping set: {len(np.unique(d['train_pids'][m]))} participants, "
          f"{m.sum()} of {len(m)} train meals ({m.mean():.1%})")
    extra = {'val': tuple(a[m] for a in train_inputs) + (train_target[m],),
             'early_stopping': EarlyStopping(**(stop_kwargs or {}))}
    return tuple(a[~m] for a in train_inputs), train_target[~m], extra


def _run_food_flat(name, model, d):
    return _run_food(name, model, d, (_flat_tokens(d['train_tok']),), (_flat_tokens(d['validation_tok']),))


def _run_iauc(name, model, d, train_inputs, validation_inputs, log_target=False):
    """Direct iAUC models: predict positive iAUC as one number.
    With log_target, the model is trained on standardised log1p(iAUC) and its predictions
    are mapped back with expm1, so it is scored in mmol*h/L like every other model."""
    if log_target:
        pred = fit_predict(name, model, train_inputs, d['train_log_iauc'], validation_inputs)
        pred = np.expm1(denormalize(np.asarray(pred).reshape(-1), d['log_iauc_mean'], d['log_iauc_std']))
    else:
        pred = fit_predict(name, model, train_inputs, d['train_iauc'], validation_inputs)
        pred = denormalize(np.asarray(pred).reshape(-1), d['iauc_mean'], d['iauc_std'])
    pred = np.clip(pred, 0, None)   # positive iAUC cannot be negative
    label = "direct, log1p target" if log_target else "direct"
    report_iauc(f"{name} ({label})", pred, d['validation_iauc'], d['validation_pids'])
    return pred


# ====================================================================== curve models: CGM only

def run_persistence(d):
    return _run_cgm('persistence', PersistenceModel(), d)


def run_cgm_ridge(d):
    return _run_cgm('cgm_ridge', RidgeRegressionModel(), d)


def run_cgm_boost(d):
    return _run_cgm('cgm_boost', GradientBoostingModel(), d)


def run_cgm_transformer(d, model_kwargs=None, fit_kwargs=None, stop_ratio=None, stop_kwargs=None):
    """stop_ratio / stop_kwargs: optional early stopping, see _early_stopping_split."""
    set_seed()
    model = CGMHistTransformerModel(**(model_kwargs or {}))
    train_inputs, train_target, stop_fit_kwargs = _early_stopping_split(
        d, (d['train_X'],), d['train_y'], stop_ratio, stop_kwargs)
    return _run_cgm('cgm_transformer', model, d, train_inputs, train_target,
                    fit_kwargs={**(fit_kwargs or {}), **stop_fit_kwargs})


# ====================================================================== curve models: food only

def run_food_mean(d):
    """Average change after any meal: what food models must beat to show the nutrients help."""
    return _run_food_flat('food_mean', MeanModel(), d)


def run_food_ridge(d):
    return _run_food_flat('food_ridge', RidgeRegressionModel(), d)


def run_food_boost(d):
    return _run_food_flat('food_boost', GradientBoostingModel(), d)


def run_food_transformer(d, model_kwargs=None, fit_kwargs=None, stop_ratio=None, stop_kwargs=None):
    """stop_ratio / stop_kwargs: optional early stopping, see _early_stopping_split."""
    set_seed()
    model = MealTransformerModel(n_features=d['train_tok'].shape[-1], **(model_kwargs or {}))
    train_inputs, train_target, stop_fit_kwargs = _early_stopping_split(
        d, (d['train_tok'], d['train_mask']), d['train_dy'], stop_ratio, stop_kwargs)
    return _run_food(model=model, name='food_transformer', d=d,
                     train_inputs=train_inputs,
                     validation_inputs=(d['validation_tok'], d['validation_mask']),
                     fit_kwargs={**(fit_kwargs or {}), **stop_fit_kwargs},
                     train_target=train_target)


# ====================================================================== direct iAUC models

def run_iauc_mean(d):
    return _run_iauc('iauc_mean', MeanModel(), d, (d['train_X'],), (d['validation_X'],))


def run_cgm_iauc_ridge(d):
    return _run_iauc('cgm_iauc_ridge', RidgeRegressionModel(), d, (d['train_X'],), (d['validation_X'],))


def run_cgm_iauc_boost(d):
    return _run_iauc('cgm_iauc_boost', GradientBoostingModel(), d, (d['train_X'],), (d['validation_X'],))


def run_food_iauc_ridge(d):
    return _run_iauc('food_iauc_ridge', RidgeRegressionModel(), d,
                     (_flat_tokens(d['train_tok']),), (_flat_tokens(d['validation_tok']),))


def run_food_iauc_boost(d):
    return _run_iauc('food_iauc_boost', GradientBoostingModel(), d,
                     (_flat_tokens(d['train_tok']),), (_flat_tokens(d['validation_tok']),))

# ======================================================================== combined CGM, Food model

def run_combined_transformer(d, model_kwargs=None, fit_kwargs=None, stop_ratio=None, stop_kwargs=None):
    """stop_ratio / stop_kwargs: optional early stopping, see _early_stopping_split."""
    set_seed()
    model = CombinedTransformerModel(n_features=d['train_tok'].shape[-1], **(model_kwargs or {}))
    train_inputs, train_target, stop_fit_kwargs = _early_stopping_split(
        d, (d['train_X'], d['train_tok'], d['train_mask'], d['train_gap']), d['train_dy'],
        stop_ratio, stop_kwargs)
    fit_kwargs = {**(fit_kwargs or {}), **stop_fit_kwargs}

    return _run_food(
        'combined_transformer', model, d,
        train_inputs=train_inputs,
        validation_inputs=(d['validation_X'], d['validation_tok'],
                           d['validation_mask'], d['validation_gap']),
        fit_kwargs=fit_kwargs,
        train_target=train_target,
    )


def run_combined_ridge(d):
    return _run_food('combined_ridge', RidgeRegressionModel(), d,
                     _combined_inputs(d, 'train'), _combined_inputs(d, 'validation'))


def run_combined_boost(d):
    return _run_food('combined_boost', GradientBoostingModel(), d,
                     _combined_inputs(d, 'train'), _combined_inputs(d, 'validation'))

# ====================================================================== MLP baselines (no attention)

def run_cgm_mlp(d):
    set_seed()
    return _run_cgm('cgm_mlp', MLPModel(n_inputs=d['train_X'].shape[1]), d)


def run_food_mlp(d):
    set_seed()
    n_inputs = _flat_tokens(d['train_tok']).shape[1]
    # Smaller hidden layers so its size matches the food Transformer (~9k parameters)
    return _run_food_flat('food_mlp', MLPModel(n_inputs=n_inputs, hidden_1=64, hidden_2=48), d)


def run_combined_mlp(d):
    set_seed()
    n_inputs = _combined_inputs(d, 'train')[0].shape[1]
    return _run_food('combined_mlp', MLPModel(n_inputs=n_inputs), d,
                     _combined_inputs(d, 'train'), _combined_inputs(d, 'validation'))

# ====================================================================== combined + metadata

def run_combined_meta_ridge(d):
    return _run_food('combined_meta_ridge', RidgeRegressionModel(), d,
                     _combined_meta_inputs(d, 'train'), _combined_meta_inputs(d, 'validation'))


def run_combined_meta_boost(d):
    return _run_food('combined_meta_boost', GradientBoostingModel(), d,
                     _combined_meta_inputs(d, 'train'), _combined_meta_inputs(d, 'validation'))

def run_combined_meta_transformer(d, model_kwargs=None, fit_kwargs=None, stop_ratio=None, stop_kwargs=None):
    """Combined Transformer + participant metadata (person token).
    stop_ratio / stop_kwargs: optional early stopping, see _early_stopping_split."""
    set_seed()
    model = CombinedMetaTransformerModel(n_features=d['train_tok'].shape[-1],
                                         n_meta=d['train_meta'].shape[1], **(model_kwargs or {}))
    train_inputs, train_target, stop_fit_kwargs = _early_stopping_split(
        d, (d['train_X'], d['train_tok'], d['train_mask'], d['train_gap'], d['train_meta']),
        d['train_dy'], stop_ratio, stop_kwargs)

    return _run_food(
        'combined_meta_transformer', model, d,
        train_inputs=train_inputs,
        validation_inputs=(d['validation_X'], d['validation_tok'], d['validation_mask'],
                           d['validation_gap'], d['validation_meta']),
        fit_kwargs={**(fit_kwargs or {}), **stop_fit_kwargs},
        train_target=train_target,
    )

def run_combined_meta_mlp(d):
    set_seed()
    n_inputs = _combined_meta_inputs(d, 'train')[0].shape[1]
    return _run_food('combined_meta_mlp', MLPModel(n_inputs=n_inputs), d,
                     _combined_meta_inputs(d, 'train'), _combined_meta_inputs(d, 'validation'))

# ==================================================================== Combined IAUC model

def run_combined_iauc_ridge(d):
    return _run_iauc('combined_iauc_ridge', RidgeRegressionModel(), d,
                     _combined_inputs(d, 'train'), _combined_inputs(d, 'validation'))


def run_combined_iauc_boost(d):
    return _run_iauc('combined_iauc_boost', GradientBoostingModel(), d,
                     _combined_inputs(d, 'train'), _combined_inputs(d, 'validation'))


def run_combined_iauc_transformer(d):
    set_seed()
    model = CombinedIAUCTransformerModel(n_features=d['train_tok'].shape[-1])
    return _run_iauc(
        'combined_iauc_transformer', model, d,
        train_inputs=(d['train_X'], d['train_tok'], d['train_mask'], d['train_gap']),
        validation_inputs=(d['validation_X'], d['validation_tok'],
                           d['validation_mask'], d['validation_gap']),
        log_target=True,
    )


# ====================================================================== saving

RESULTS_DIR = "results"


def _git_tag():
    """Short commit hash, with '-dirty' if tracked files have uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD") or "nogit"
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def save_predictions(curves, iaucs, d):
    """
    Save validation predictions and ground truth to results/ so they can be plotted
    without retraining. results/ is git-ignored: the arrays are participant-level data.

    Keys: 'curve__<model>' (n, 8) mmol/L, 'iauc__<model>' (n,) mmol*h/L, plus the
    validation targets, baseline, observed iAUC, participant ids and meal-in-target flag.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"predictions_{_git_tag()}_{time.strftime('%Y%m%d-%H%M%S')}.npz")
    arrays = {f"curve__{name}": np.asarray(pred) for name, pred in curves.items()}
    arrays.update({f"iauc__{name}": np.asarray(pred) for name, pred in iaucs.items()})
    np.savez(
        path, **arrays,
        validation_y=d['validation_y'],
        validation_baseline=d['validation_baseline'],
        validation_iauc=d['validation_iauc'],
        validation_pids=np.asarray(d['validation_pids']).astype(str),
        validation_meal_in_target=d['validation_meal_in_target'],
    )
    print(f"predictions saved to {path}")
    return path


# ====================================================================== main

def main():
    d = prepare_data()

    # Comment out (with #) the models you don't want to run.
    # Not with a """ string: Python glues it to the next key and renames that model.
    curves = {
        'persistence': run_persistence(d),
        'cgm_ridge': run_cgm_ridge(d),
        'cgm_boost': run_cgm_boost(d),
        'cgm_transformer': run_cgm_transformer(d),
        'cgm_mlp': run_cgm_mlp(d),

        'food_mean': run_food_mean(d),
        'food_ridge': run_food_ridge(d),
        'food_boost': run_food_boost(d),
        'food_transformer': run_food_transformer(d),
        'food_mlp': run_food_mlp(d),

        'combined_ridge': run_combined_ridge(d),
        'combined_boost': run_combined_boost(d),
        'combined_transformer': run_combined_transformer(d, stop_ratio=0.1),
        'combined_mlp': run_combined_mlp(d),

        # Metadata models are opt-in until meal-time availability is confirmed (O-12).
        # 'combined_meta_ridge': run_combined_meta_ridge(d),
        # 'combined_meta_boost': run_combined_meta_boost(d),
        # 'combined_meta_mlp': run_combined_meta_mlp(d),
        # 'combined_meta_transformer': run_combined_meta_transformer(d, stop_ratio=0.1),
    }

    # Direct iAUC models: one number per meal (mmol*h/L)
    iaucs = {
        # 'iauc_mean': run_iauc_mean(d),
        # 'cgm_iauc_ridge': run_cgm_iauc_ridge(d),
        # 'cgm_iauc_boost': run_cgm_iauc_boost(d),
        # 'food_iauc_ridge': run_food_iauc_ridge(d),
        # 'food_iauc_boost': run_food_iauc_boost(d),
        'combined_iauc_ridge': run_combined_iauc_ridge(d),
        'combined_iauc_boost': run_combined_iauc_boost(d),
        'combined_iauc_transformer': run_combined_iauc_transformer(d),
    }

    save_predictions(curves, iaucs, d)

    # Paired comparisons on the same meals (CI containing 0 = no clear difference)
    print("--------------------------------------------------------------------paired comparisons")
    pairs = [
        ('cgm_transformer', 'cgm_boost'),
        ('food_transformer', 'food_boost'),
        ('food_boost', 'food_mean'),
        ('cgm_transformer', 'food_transformer'),
        ('combined_transformer', 'cgm_transformer'),
        ('combined_transformer', 'food_transformer'),
        ('combined_transformer', 'combined_boost'),
        ('combined_boost', 'cgm_boost'),
        # Transformer vs MLP: same inputs and training, only attention differs
        ('cgm_transformer', 'cgm_mlp'),
        ('food_transformer', 'food_mlp'),
        ('combined_transformer', 'combined_mlp'),
        ('combined_mlp', 'combined_boost'),
        # Does participant metadata help? Same model, with vs without
        ('combined_meta_ridge', 'combined_ridge'),
        ('combined_meta_boost', 'combined_boost'),
        ('combined_meta_mlp', 'combined_mlp'),
        ('combined_meta_transformer', 'combined_transformer'),
        ('combined_meta_transformer', 'combined_meta_boost'),
    ]
    for a, b in pairs:
        if a in curves and b in curves:
            compare_curves(a, curves[a], b, curves[b], d['validation_y'], d['validation_pids'])


if __name__ == "__main__":
    main()