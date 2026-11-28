import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor


# Every model follows the same interface:
#   fit(X, y)  -> trains on normalised train arrays, returns self
#   predict(X) -> normalised predictions, shape (n, n_horizons)


class PersistenceModel:
    """Predicts the anchor glucose (last history value) for every horizon."""

    def __init__(self, n_horizons=8):
        self.n_horizons = n_horizons

    def fit(self, X, y):
        # Nothing to learn
        return self

    def predict(self, X):
        return np.repeat(X[:, -1:], self.n_horizons, axis=1)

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

    def __init__(self,):
        self.model = MultiOutputRegressor(HistGradientBoostingRegressor())

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)
