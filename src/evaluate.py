import numpy as np

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0   # same seed everywhere, so every model is scored on the same resamples


def rmse_per_horizon(pred, true):
    """
    Root mean squared error for each horizon (one value per column).

    Args:
        pred, true (np.ndarray): shape (n, n_horizons), same units (mmol/L).

    Returns:
        np.ndarray of shape (n_horizons,).
    """
    return np.sqrt(((pred - true) ** 2).mean(axis=0))


def mae_per_horizon(pred, true):
    """Mean absolute error for each horizon, shape (n_horizons,)."""
    return np.abs(pred - true).mean(axis=0)


# ---------------------------------------------------------------- participant-level helpers

def _per_participant_sums(err, pids):
    """
    Sum the errors per participant.

    Args:
        err (np.ndarray): (n,) or (n, k) per-meal errors (e.g. squared errors).
        pids (np.ndarray): (n,) participant id of each meal.

    Returns:
        sums (n_participants, k), counts (n_participants,)
    """
    err = err.reshape(len(err), -1)
    _, idx = np.unique(pids, return_inverse=True)
    n_p = idx.max() + 1
    sums = np.zeros((n_p, err.shape[1]))
    np.add.at(sums, idx, err)
    counts = np.bincount(idx, minlength=n_p)
    return sums, counts


def _bootstrap_indices(n_participants):
    """Resample participants with replacement; identical for every call with the same n_participants."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, n_participants, size=(N_BOOTSTRAP, n_participants))


def _pooled_and_balanced(sums, counts, root):
    """
    Pooled metric: every meal weighs the same.
    Balanced metric: every participant weighs the same (mean of per-participant metrics).
    Both are averaged over the columns (horizons). root=True for RMSE, False for MAE / bias.
    """
    f = np.sqrt if root else (lambda x: x)
    pooled = f(sums.sum(0) / counts.sum()).mean()
    balanced = f((sums / counts[:, None]).mean(0)).mean()
    return pooled, balanced


def _bootstrap_ci(sums, counts, root):
    """95% CI of the pooled and balanced metric, resampling participants."""
    boot = _bootstrap_indices(len(counts))
    stats = np.array([_pooled_and_balanced(sums[b], counts[b], root) for b in boot])
    return np.percentile(stats, [2.5, 97.5], axis=0)   # rows: low/high, cols: pooled/balanced


def _fmt(values):
    return ", ".join(f"{x:.3f}" for x in values)


# ---------------------------------------------------------------- reports

def report_curve(name, pred, true, pids, meal_in_target):
    """
    Curve metrics in mmol/L (slide 5): RMSE and MAE overall and per horizon,
    meal-pooled and participant-balanced, with 95% participant-bootstrap CIs,
    plus RMSE on meals with no other meal in the target window.
    """
    sq_sums, counts = _per_participant_sums((pred - true) ** 2, pids)
    abs_sums, _ = _per_participant_sums(np.abs(pred - true), pids)

    rmse_pool, rmse_bal = _pooled_and_balanced(sq_sums, counts, root=True)
    mae_pool, mae_bal = _pooled_and_balanced(abs_sums, counts, root=False)
    rmse_ci = _bootstrap_ci(sq_sums, counts, root=True)
    mae_ci = _bootstrap_ci(abs_sums, counts, root=False)

    print(f"{name} curve, n={len(true)} meals / {len(counts)} participants")
    print(f"  RMSE per horizon (mmol/L): {_fmt(rmse_per_horizon(pred, true))}")
    print(f"  MAE  per horizon (mmol/L): {_fmt(mae_per_horizon(pred, true))}")
    print(f"  mean RMSE  pooled {rmse_pool:.3f} [{rmse_ci[0, 0]:.3f}, {rmse_ci[1, 0]:.3f}]"
          f" | participant-balanced {rmse_bal:.3f} [{rmse_ci[0, 1]:.3f}, {rmse_ci[1, 1]:.3f}]")
    print(f"  mean MAE   pooled {mae_pool:.3f} [{mae_ci[0, 0]:.3f}, {mae_ci[1, 0]:.3f}]"
          f" | participant-balanced {mae_bal:.3f} [{mae_ci[0, 1]:.3f}, {mae_ci[1, 1]:.3f}]")

    clean = ~meal_in_target
    print(f"  no other meal in target window (n={clean.sum()}): "
          f"mean RMSE {rmse_per_horizon(pred[clean], true[clean]).mean():.3f}")


def report_iauc(name, pred, true, pids):
    """
    Positive iAUC metrics in mmol*h/L (slide 5): MAE and signed bias (pred - true),
    pooled and participant-balanced, with 95% participant-bootstrap CIs.
    """
    err = pred - true
    abs_sums, counts = _per_participant_sums(np.abs(err), pids)
    bias_sums, _ = _per_participant_sums(err, pids)

    mae_pool, mae_bal = _pooled_and_balanced(abs_sums, counts, root=False)
    bias_pool, bias_bal = _pooled_and_balanced(bias_sums, counts, root=False)
    mae_ci = _bootstrap_ci(abs_sums, counts, root=False)
    bias_ci = _bootstrap_ci(bias_sums, counts, root=False)

    print(f"{name} positive iAUC (mmol*h/L), observed mean {true.mean():.3f}")
    print(f"  MAE   pooled {mae_pool:.3f} [{mae_ci[0, 0]:.3f}, {mae_ci[1, 0]:.3f}]"
          f" | participant-balanced {mae_bal:.3f} [{mae_ci[0, 1]:.3f}, {mae_ci[1, 1]:.3f}]")
    print(f"  bias  pooled {bias_pool:+.3f} [{bias_ci[0, 0]:+.3f}, {bias_ci[1, 0]:+.3f}]"
          f" | participant-balanced {bias_bal:+.3f} [{bias_ci[0, 1]:+.3f}, {bias_ci[1, 1]:+.3f}]")


def compare_curves(name_a, pred_a, name_b, pred_b, true, pids):
    """
    Paired comparison of two models on the same meals: difference in pooled mean RMSE (a - b)
    with a 95% participant-bootstrap CI. A CI that contains 0 means no clear difference.
    """
    sa, counts = _per_participant_sums((pred_a - true) ** 2, pids)
    sb, _ = _per_participant_sums((pred_b - true) ** 2, pids)

    def diff(idx):
        n = counts[idx].sum()
        return np.sqrt(sa[idx].sum(0) / n).mean() - np.sqrt(sb[idx].sum(0) / n).mean()

    point = diff(np.arange(len(counts)))
    boot = np.array([diff(b) for b in _bootstrap_indices(len(counts))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name_a} - {name_b}: mean RMSE difference {point:+.3f} mmol/L [{lo:+.3f}, {hi:+.3f}]")