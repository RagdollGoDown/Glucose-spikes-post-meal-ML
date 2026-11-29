from src.data import (
    load_data, windows_to_arrays, extract_normalisation_stats,
    normalize, denormalize,
)
from src.models import PersistenceModel, RidgeRegressionModel, GradientBoostingModel, CGMHistTransformerModel
from src.evaluate import rmse_per_horizon
import time
import torch
import numpy as np

DATA_DIR = "transformer_data"
SEED = 42

def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_meals, validation_meals, food_windows = load_data(
        f"{DATA_DIR}/glucose.csv",
        f"{DATA_DIR}/food.csv",
        f"{DATA_DIR}/metadata.csv",
        f"{DATA_DIR}/calendar.csv.gz",
    )

    print(f"train participants: {len(train_meals)}, validation participants: {len(validation_meals)}")
    print(f"food windows: {len(food_windows)}")

    train_meal_ids, train_X, train_y = windows_to_arrays(food_windows, 'train')
    print(f"train: {len(train_meal_ids)} meals, history {train_X.shape}, target {train_y.shape}")
    validation_meal_ids, validation_X, validation_y = windows_to_arrays(food_windows, 'validation')
    print(f"validation: {len(validation_meal_ids)} meals, history {validation_X.shape}, target {validation_y.shape}")

    # We normalize by the training data as doing it by validation data is a leakage
    train_mean, train_std = extract_normalisation_stats(train_X, train_y)
    print(f"normalisation stats (train, mmol/L): mean {train_mean:.4f}, std {train_std:.4f}")

    train_X, train_y = normalize(train_X, train_mean, train_std), normalize(train_y, train_mean, train_std)
    validation_X, validation_y = normalize(validation_X, train_mean, train_std), normalize(validation_y, train_mean, train_std)

    # Each model: fit on normalised train, predict normalised validation,
    # then denormalise once so RMSE is in mmol/L
    models = {
        #'persistence': PersistenceModel(),
        #'ridge': RidgeRegressionModel(),
        #'boost': GradientBoostingModel(),
        'CGMTransformer': CGMHistTransformerModel(),
    }

    for name, model in models.items():

        print(f"--------------------------------------------------------------------{name}")

        training_start = time.perf_counter()
        model.fit(train_X, train_y)

        prediction_start = time.perf_counter()
        pred_normalized = model.predict(validation_X)

        elapsed = time.perf_counter()
        print(f"{name} train time: {(prediction_start - training_start) * 1000:.3f} ms, "
              f"prediction time: {(elapsed - prediction_start) * 1000:.3f} ms")

        pred = denormalize(pred_normalized, train_mean, train_std)
        true = denormalize(validation_y, train_mean, train_std)
        rmse = rmse_per_horizon(pred, true)
        print(f"{name} validation RMSE per 15 min horizon (mmol/L): " + ", ".join(f"{x:.3f}" for x in rmse))
        print(f"{name} validation RMSE mean: {rmse.mean():.3f}")


if __name__ == "__main__":
    main()
