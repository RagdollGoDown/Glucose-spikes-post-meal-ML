import numpy as np


def rmse_per_horizon(pred, true):
    """
    Root mean squared error for each horizon (one value per column).

    Args:
        pred, true (np.ndarray): shape (n, n_horizons), same units (mmol/L).

    Returns:
        np.ndarray of shape (n_horizons,).
    """
    return np.sqrt(((pred - true) ** 2).mean(axis=0))
