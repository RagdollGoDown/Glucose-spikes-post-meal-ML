import pandas as pd
import numpy as np
from collections import Counter

HISTORY_S = (11 * 60 + 45) * 60  # 11h45 of CGM history before the anchor, in seconds
MAX_GAP_SIZE = 20 * 60  # 20 minutes in seconds
NB_SAMPLES = 48  # history grid points: 12 h at 15 min steps (incl. the anchor)
N_HORIZONS = 8  # target horizons: +15 ... +120 min
STEP_S = 900  # 15 min grid step in seconds

FOOD_COLUMNS = [
    'participant_id', 'food_record_id', 'meal_time_s',
    'energy_kcal_eaten', 'carb_eaten', 'fat_eaten', 'protein_eaten',
    'fiber_eaten', 'sugar_eaten', 'alcohol_eaten',
]


def extract_history_window(times, values, start_time, end_time):
    """Return (window, None) on success, or (None, reason) when the check fails."""
    start = np.searchsorted(times, start_time)
    end = np.searchsorted(times, end_time, side='right')

    raw_window_times, raw_window_values = times[start:end], values[start:end]

    # don't count the rows with gaps too big (we choose 20 min as a limit)
    if len(raw_window_times) <= 1:
        return None, 'history: fewer than 2 readings'
    if np.diff(raw_window_times).max() > MAX_GAP_SIZE:
        return None, 'history: interior gap'
    if raw_window_times[0] - start_time > MAX_GAP_SIZE:
        return None, 'history: first reading too late'
    if end_time - raw_window_times[-1] > MAX_GAP_SIZE:
        return None, 'history: last reading too early'

    # Interpolate to 15 min increments
    grid = np.linspace(start_time, end_time, NB_SAMPLES)
    return np.interp(grid, raw_window_times, raw_window_values), None


def extract_target_window(times, values, meal_time):
    """Return (window, None) on success, or (None, reason) when the check fails."""
    # Target times: 15, 30, ..., 120 min after the meal
    target_times = np.arange(1, N_HORIZONS + 1) * STEP_S + meal_time

    # Index of the first real reading at or after each target
    after = np.searchsorted(times, target_times)

    for target, i in zip(target_times, after):
        if i == 0:
            return None, 'target: no reading before'
        if i == len(times):
            return None, 'target: no reading after'
        if target - times[i - 1] > MAX_GAP_SIZE:
            return None, 'target: reading before too early'
        if times[i] - target > MAX_GAP_SIZE:
            return None, 'target: reading after too late'

    # Every target is bracketed by real readings, so interpolation is safe
    return np.interp(target_times, times, values), None


def get_food_windows(glucose, meals):
    """
    Build the history and target windows for each meal.

    Args:
        glucose (pd.DataFrame): glucose readings with participant_id, time_s
            and glucose_mmol_L, sorted by time_s.
        meals (pd.DataFrame): merged meal table with anchor_time_s (anchor time),
            meal_time_s, food_record_id and split, already filtered to
            valid anchors.

    Returns:
        food_windows (dict): food_record_id -> {'split', 'history_window', 'target_window'}
    """
    food_windows = {}
    failures = Counter()

    for pid, g in glucose.groupby('participant_id'):
        times = g['time_s'].to_numpy()
        values = g['glucose_mmol_L'].to_numpy()
        participant_meals = meals[meals['participant_id'] == pid].sort_values('meal_time_s')

        for _, meal in participant_meals.iterrows():
            anchor_time = meal['anchor_time_s']

            history, reason = extract_history_window(times, values, anchor_time - HISTORY_S, anchor_time)
            if reason is not None:
                failures[reason] += 1
                continue

            target, reason = extract_target_window(times, values, meal['meal_time_s'])
            if reason is not None:
                failures[reason] += 1
                continue

            food_windows[meal['food_record_id']] = {
                'split': meal['split'],
                'history_window': history,
                'target_window': target,
            }

    for reason, count in sorted(failures.items()):
        print(f"  {reason}: {count}")

    return food_windows


def load_data(glucose_file_path, food_file_path, metadata_file_path, calendar_file_path):
    """
    Load glucose and meal data and build the windows for Cohort B.

    Only Cohort B participants with split 'train' or 'validation' are used.
    Cohort C is never loaded.

    Only meals with a valid anchor get windows (food_windows). A valid anchor is a
    glucose reading no more than 20 minutes before the meal.

    Returns:
        train_meals (dict): participant_id -> DataFrame of that participant's
            training meals, valid anchor or not, in time order (for prior-meal features).
        validation_meals (dict): same for validation participants.
        food_windows (dict): food_record_id -> {'split', 'history_window', 'target_window'},
            for valid-anchor meals with both windows.
    """
    # CODE FROM THE DATASET README
    glucose = pd.read_csv(glucose_file_path, keep_default_na=False)
    food = pd.read_csv(food_file_path, keep_default_na=False)
    metadata = pd.read_csv(metadata_file_path, keep_default_na=False)
    calendar = pd.read_csv(calendar_file_path)  # not used yet

    # Development participants: Cohort B, train or validation
    dev = metadata.loc[
        (metadata['cohort'] == 'cohort_b') & metadata['split'].isin(['train', 'validation']),
        ['participant_id', 'split'],
    ]

    print(f"Cohort C removal count : {len(metadata)- len(dev)}")

    # Glucose: keep dev participants, numeric columns (split is attached to food instead)
    glucose = glucose.merge(dev, on='participant_id', how='inner', validate='many_to_one')
    glucose['time_s'] = pd.to_numeric(glucose['time_s'])
    glucose['glucose_mmol_L'] = pd.to_numeric(glucose['glucose_mmol_L'])
    glucose = glucose[['participant_id', 'time_s', 'glucose_mmol_L']].sort_values('time_s')

    # Food: keep dev participants and attach their split, so no dev meal loses it
    food = food.loc[food['participant_id'].isin(dev['participant_id']), FOOD_COLUMNS]
    food = food.merge(dev, on='participant_id', how='inner')
    food['meal_time_s'] = pd.to_numeric(food['meal_time_s'])
    food = food.sort_values('meal_time_s')

    # Latest glucose reading at or before each meal, per participant
    meals_with_anchor = pd.merge_asof(
        food, glucose,
        left_on='meal_time_s', right_on='time_s',
        by='participant_id', direction='backward',
    ).rename(columns={'time_s': 'anchor_time_s'})

    # Meals whose anchor reading is too old get no windows
    meals_with_anchor['valid_anchor'] = (meals_with_anchor['meal_time_s'] - meals_with_anchor['anchor_time_s']) <= MAX_GAP_SIZE
    valid_anchor_meals = meals_with_anchor[meals_with_anchor['valid_anchor']]

    print(f"Failed anchor check : {len(meals_with_anchor)- len(valid_anchor_meals)}")

    food_windows = get_food_windows(glucose, valid_anchor_meals)

    print(f"Removed by history or target check : {len(valid_anchor_meals) - len(food_windows)}")

    # All dev meals, valid anchor or not, for prior-meal features.
    # merge_asof keeps the meal table's time order, so each group is already chronological.
    meals_by_split = {
        split: {
            pid: g for pid, g in meals_with_anchor[meals_with_anchor['split'] == split].groupby('participant_id')
        }
        for split in ['train', 'validation']
    }

    return meals_by_split['train'], meals_by_split['validation'], food_windows


def windows_to_arrays(food_windows, split):
    """
    Stack the windows of one split into arrays (values in mmol/L, not standardised yet).

    Returns:
        meal_ids (list): food_record_id for each row, in the same order as X and y.
        X (np.ndarray): history windows, shape (n, NB_SAMPLES).
        y (np.ndarray): target windows at +15 ... +120 min, shape (n, N_HORIZONS).
    """
    meal_ids = [k for k, v in food_windows.items() if v['split'] == split]

    if not meal_ids:
        return meal_ids, np.empty((0, NB_SAMPLES)), np.empty((0, N_HORIZONS))

    X = np.stack([food_windows[k]['history_window'] for k in meal_ids])
    y = np.stack([food_windows[k]['target_window'] for k in meal_ids])
    return meal_ids, X, y


def extract_normalisation_stats(X, y):
    """
    Mean and standard deviation of all history and target values (mmol/L).

    Raises ValueError if there are no values, since a zero std would break normalize().
    """
    values = np.concatenate([X.ravel(), y.ravel()])

    if len(values) == 0:
        raise ValueError("extract_normalisation_stats: no values to compute statistics from")

    return values.mean(), values.std()


def normalize(x, mean, std):
    """Standardise values with a given mean and standard deviation."""
    return (x - mean) / std


def denormalize(x, mean, std):
    """Convert standardised values back to mmol/L."""
    return x * std + mean

