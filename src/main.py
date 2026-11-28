from src.data import load_data, windows_to_arrays

DATA_DIR = "transformer_data"

def main():
    train_meals, validation_meals, food_windows = load_data(
        f"{DATA_DIR}/glucose.csv",
        f"{DATA_DIR}/food.csv",
        f"{DATA_DIR}/metadata.csv",
        f"{DATA_DIR}/calendar.csv.gz",
    )

    print(f"train participants: {len(train_meals)}, validation participants: {len(validation_meals)}")
    print(f"food windows: {len(food_windows)}")

    for split in ['train', 'validation']:
        meal_ids, X, y = windows_to_arrays(food_windows, split)
        print(f"{split}: {len(meal_ids)} meals, history {X.shape}, target {y.shape}")

        


if __name__ == "__main__":
    main()
