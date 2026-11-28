from src.data import load_data

DATA_DIR = "transformer_data"

def main():
    train_meals, validation_meals, food_windows = load_data(
        f"{DATA_DIR}/glucose.csv",
        f"{DATA_DIR}/food.csv",
        f"{DATA_DIR}/metadata.csv",
        f"{DATA_DIR}/calendar.csv.gz",
    )

    print(f"train meals: {len(train_meals)}, validation meals: {len(validation_meals)}")
    print(f"food windows: {len(food_windows)}")
    

if __name__ == "__main__":
    main()
