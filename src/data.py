import pandas as pd
import numpy as np
from collections import Counter

HISTORY_S = (11 * 60 + 45) * 60  # 11h45 of CGM history before the anchor, in seconds
MAX_GAP_SIZE = 20 * 60  # 20 minutes in seconds
NB_SAMPLES = 48  # history grid points: 12 h at 15 min steps (incl. the anchor)
N_HORIZONS = 8  # target horizons: +15 ... +120 min
STEP_S = 900  # 15 min grid step in seconds
MEAL_GAP_S = 15 * 60  # food rows closer than this are one meal
MAX_MEALS = 8  # meal tokens: current meal + up to 7 prior meals
MEAL_HISTORY_S = 12 * 3600  # prior meals within the last 12 h

NUTRIENT_COLUMNS = [
    'energy_kcal_eaten', 'carb_eaten', 'fat_eaten', 'protein_eaten',
    'fiber_eaten', 'sugar_eaten', 'alcohol_eaten',
]
CLOCK_COLUMN = 'local_minute_of_day'  # local clock time of the meal (a model input)
DISAGREEMENT_COLUMN = 'local_time_disagreement_minutes'  # canonical vs reported eating time
FOOD_COLUMNS = [
    'participant_id', 'food_record_id', 'meal_time_s', CLOCK_COLUMN,
    'combined_name', 'eaten_quantity_in_gram',
] + NUTRIENT_COLUMNS

# Meal token layout: [nutrients..., sin(clock), cos(clock), hours before current meal, is-current flag]
N_TOKEN_FEATURES = len(NUTRIENT_COLUMNS) + 4

META_NUMERIC = {'age_years':None, 'bmi':None}           # value used for missing entries; None = training median
META_CATEGORICAL = ['gender_recorded', 'smoking'] # one-hot, categories seen in training


def audit_meal_time_disagreement(food):
    """Print how often the canonical and the separately reported eating times disagree (478 cases)."""
    if DISAGREEMENT_COLUMN not in food.columns:
        print(f"Meal-time audit: column '{DISAGREEMENT_COLUMN}' not found, check data_dictionary.json")
        return
    d = pd.to_numeric(food[DISAGREEMENT_COLUMN], errors='coerce').abs()
    print(f"Meal-time audit: {d.isna().sum()} missing, {(d > 0).sum()} rows disagree, "
          f"{(d > 15).sum()} by > 15 min, {(d > 60).sum()} by > 60 min, max {d.max():.0f} min")


def group_meals(food):
    """Merge food rows of one participant less than MEAL_GAP_S apart into one meal."""
    food = food.copy()
    for c in NUTRIENT_COLUMNS + [CLOCK_COLUMN, 'eaten_quantity_in_gram']:
        food[c] = pd.to_numeric(food[c], errors='coerce')   # cells are strings; audit the NaNs
    food = food.sort_values(['participant_id', 'meal_time_s'])
    new_meal = food.groupby('participant_id')['meal_time_s'].diff().fillna(np.inf) > MEAL_GAP_S
    food['meal_id'] = new_meal.cumsum()
    grouped = food.groupby('meal_id', as_index=False).agg(
        participant_id=('participant_id', 'first'),
        split=('split', 'first'),
        meal_time_s=('meal_time_s', 'first'),
        **{CLOCK_COLUMN: (CLOCK_COLUMN, 'first')},           # clock time of the first item
        **{c: (c, 'sum') for c in NUTRIENT_COLUMNS},
        eaten_quantity_in_gram=(
            'eaten_quantity_in_gram',
            lambda values: values.sum(min_count=1),
        ),
        combined_name=(
            'combined_name',
            lambda values: ' ; '.join(
                str(value).strip()
                for value in values
                if pd.notna(value) and str(value).strip()
            ),
        ),
    )
    return grouped


def extract_history_window(times, values, start_time, end_time, history_samples=NB_SAMPLES):
    """Return a uniformly sampled window, or (None, reason) when the quality check fails."""
    if history_samples < 2:
        raise ValueError("extract_history_window: history_samples must be at least 2")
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
    grid = np.linspace(start_time, end_time, history_samples)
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


def get_food_windows(glucose, meals, history_s=HISTORY_S, history_samples=NB_SAMPLES):
    """
    Build the history and target windows for each meal.

    Args:
        glucose (pd.DataFrame): glucose readings with participant_id, time_s
            and glucose_mmol_L, sorted by time_s.
        meals (pd.DataFrame): merged meal table with anchor_time_s (anchor time),
            meal_time_s, meal_id and split, already filtered to
            valid anchors.

    Returns:
        food_windows (dict): meal_id -> {'split', 'participant_id', 'meal_time_s', 'history_window', 'target_window'}
    """
    if history_s <= 0:
        raise ValueError("get_food_windows: history_s must be positive")
    if history_samples < 2:
        raise ValueError("get_food_windows: history_samples must be at least 2")
    food_windows = {}
    failures = Counter()

    for pid, g in glucose.groupby('participant_id'):
        times = g['time_s'].to_numpy()
        values = g['glucose_mmol_L'].to_numpy()
        participant_meals = meals[meals['participant_id'] == pid].sort_values('meal_time_s')

        for _, meal in participant_meals.iterrows():
            anchor_time = meal['anchor_time_s']

            history, reason = extract_history_window(
                times,
                values,
                anchor_time - history_s,
                anchor_time,
                history_samples=history_samples,
            )
            if reason is not None:
                failures[reason] += 1
                continue

            target, reason = extract_target_window(times, values, meal['meal_time_s'])
            if reason is not None:
                failures[reason] += 1
                continue

            food_windows[meal['meal_id']] = {
                'split': meal['split'],
                'participant_id': pid,
                'meal_time_s': meal['meal_time_s'],
                'history_window': history,
                'target_window': target,
                'anchor_gap_s': meal['meal_time_s'] - anchor_time
            }

    for reason, count in sorted(failures.items()):
        print(f"  {reason}: {count}")

    return food_windows

def build_metadata_features(metadata_path, train_pids):
    """participant_id -> feature vector. Stats and categories from training participants only."""
    meta = pd.read_csv(metadata_path, keep_default_na=False).set_index('participant_id')
    is_train = meta.index.isin(np.unique(train_pids))
    cols = []
    for c, default in META_NUMERIC.items():
        v = pd.to_numeric(meta[c], errors='coerce')
        fill = v[is_train].median() if default is None else default
        filled = v.fillna(fill)
        # standardise with the FILLED training values, so a default like 0 is on the same scale
        mean, std = filled[is_train].mean(), filled[is_train].std() + 1e-6
        cols.append(((filled - mean) / std).rename(c))
        cols.append(v.isna().astype(float).rename(f'{c}_missing'))   # tells the model it was missing
    for c in META_CATEGORICAL:
        for cat in sorted(meta.loc[is_train, c].unique()):           # categories seen in training
            cols.append((meta[c] == cat).astype(float).rename(f'{c}={cat}'))
    feats = pd.concat(cols, axis=1)
    return {pid: row.to_numpy(np.float32) for pid, row in feats.iterrows()}, list(feats.columns)


def load_data(
    glucose_file_path,
    food_file_path,
    metadata_file_path,
    history_s=HISTORY_S,
    history_samples=NB_SAMPLES,
):
    """
    Load glucose and meal data and build the windows for Cohort B.

    Only Cohort B participants with split 'train' or 'validation' are used.
    Cohort C is never loaded.

    Only meals with a valid anchor get windows (food_windows). A valid anchor is a
    glucose reading no more than 20 minutes before the meal.
    history_s and history_samples can be overridden for controlled history-length
    experiments; the default keeps the existing 11h45, 48-sample pipeline.

    Returns:
        train_meals (dict): participant_id -> DataFrame of that participant's
            training meals, valid anchor or not, in time order (for prior-meal features).
        validation_meals (dict): same for validation participants.
        food_windows (dict): meal_id -> {'split', 'participant_id', 'meal_time_s', 'history_window', 'target_window'},
            for valid-anchor meals with both windows.
    """
    # CODE FROM THE DATASET README
    glucose = pd.read_csv(glucose_file_path, keep_default_na=False)
    food = pd.read_csv(food_file_path, keep_default_na=False)
    metadata = pd.read_csv(metadata_file_path, keep_default_na=False)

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
    food = food.loc[food['participant_id'].isin(dev['participant_id'])]
    audit_meal_time_disagreement(food)
    food = food[FOOD_COLUMNS]
    food = food.merge(dev, on='participant_id', how='inner')
    food['meal_time_s'] = pd.to_numeric(food['meal_time_s'])

    n_rows = len(food)
    food = group_meals(food)
    print(f"Grouped {n_rows} food rows into {len(food)} meals")
    food = food.sort_values('meal_time_s')  # required by merge_asof

    # Latest glucose reading at or before each meal, per participant
    meals_with_anchor = pd.merge_asof(
        food, glucose,
        left_on='meal_time_s', right_on='time_s',
        by='participant_id', direction='backward',
    ).rename(columns={'time_s': 'anchor_time_s'})

    # Meals whose anchor reading is too old get no windows
    has_valid_anchor = (meals_with_anchor['meal_time_s'] - meals_with_anchor['anchor_time_s']) <= MAX_GAP_SIZE
    valid_anchor_meals = meals_with_anchor[has_valid_anchor]

    print(f"Failed anchor check : {len(meals_with_anchor)- len(valid_anchor_meals)}")

    food_windows = get_food_windows(
        glucose,
        valid_anchor_meals,
        history_s=history_s,
        history_samples=history_samples,
    )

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


def windows_to_arrays(food_windows, split, history_samples=NB_SAMPLES):
    """
    Stack the windows of one split into arrays (values in mmol/L, not standardised yet).

    Returns:
        meal_ids (list): meal_id for each row, in the same order as X and y.
        X (np.ndarray): history windows, shape (n, history_samples).
        y (np.ndarray): target windows at +15 ... +120 min, shape (n, N_HORIZONS).
    """
    if history_samples < 2:
        raise ValueError("windows_to_arrays: history_samples must be at least 2")
    meal_ids = [k for k, v in food_windows.items() if v['split'] == split]

    if not meal_ids:
        return meal_ids, np.empty((0, history_samples)), np.empty((0, N_HORIZONS))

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



def meals_to_tokens(food_windows, meal_ids, meals_by_pid):
    """
    Returns tokens (n, MAX_MEALS, F), pad mask (n, MAX_MEALS) [True = padding],
    and a flag for meals followed by another meal within the target window.
    Token 0 is the current meal; only earlier meals are used.
    Token layout: [nutrients..., sin(clock), cos(clock), hours before current meal, is-current flag]
    """
    tokens = np.zeros((len(meal_ids), MAX_MEALS, N_TOKEN_FEATURES), dtype=np.float32)
    mask = np.ones((len(meal_ids), MAX_MEALS), dtype=bool)
    meal_in_target = np.zeros(len(meal_ids), dtype=bool)

    for r, mid in enumerate(meal_ids):
        w = food_windows[mid]
        pm = meals_by_pid[w['participant_id']]
        t0 = w['meal_time_s']
        times = pm['meal_time_s'].to_numpy()
        nutr = pm[NUTRIENT_COLUMNS].to_numpy(dtype=float)
        clock = 2 * np.pi * pm[CLOCK_COLUMN].to_numpy(dtype=float) / (24 * 60)

        k = np.flatnonzero(pm['meal_id'].to_numpy() == mid)[0]
        prior = [j for j in range(k - 1, -1, -1) if t0 - times[j] <= MEAL_HISTORY_S]
        for slot, j in enumerate([k] + prior[:MAX_MEALS - 1]):
            tokens[r, slot, :-4] = np.log1p(np.clip(np.nan_to_num(nutr[j]), 0, None))
            # Clock time on a circle so 23:59 and 00:00 are close; missing clock -> (0, 0)
            tokens[r, slot, -4] = np.nan_to_num(np.sin(clock[j]))
            tokens[r, slot, -3] = np.nan_to_num(np.cos(clock[j]))
            tokens[r, slot, -2] = (t0 - times[j]) / 3600.0
            tokens[r, slot, -1] = float(slot == 0)
            mask[r, slot] = False

        meal_in_target[r] = k + 1 < len(times) and times[k + 1] - t0 <= N_HORIZONS * STEP_S
    return tokens, mask, meal_in_target


def extract_token_stats(tokens, mask):
    """Mean/std per token feature over real (non-padded) tokens; the current-meal flag is left as 0/1."""
    real = tokens[~mask]
    mean, std = real.mean(0), real.std(0) + 1e-6
    mean[-1], std[-1] = 0.0, 1.0
    return mean, std


def normalize_tokens(tokens, mask, mean, std):
    """Standardise token features and zero the padded slots."""
    out = (tokens - mean) / std
    out[mask] = 0.0
    return out.astype(np.float32)


def meal_participants(food_windows, meal_ids):
    """Participant id of each meal, aligned with meal_ids (for participant-level evaluation)."""
    return np.array([food_windows[m]['participant_id'] for m in meal_ids])


def stop_mask(pids, ratio, seed=42):
    """
    Participant-level split of the train meals into a fit part and an early-stopping part.

    A fraction `ratio` of the PARTICIPANTS (not of the meals) is drawn at random; all of
    their meals go to the stopping part, so no person is on both sides.

    Args:
        pids (np.ndarray): participant id of each meal, aligned with the train arrays.
        ratio (float): share of participants in the stopping part, strictly between 0 and 1.
        seed (int): fixed so that every run (e.g. every Optuna trial) gets the same split.

    Returns:
        np.ndarray of bool, shape (len(pids),): True = early-stopping meal, False = fit meal.
    """
    participants = np.unique(pids)   # sorted, so the draw only depends on the seed
    n_stop = round(ratio * len(participants))
    if not 0 < n_stop < len(participants):
        raise ValueError(f"stop_mask: ratio {ratio} gives {n_stop} of {len(participants)} "
                         "participants in the stopping part; both parts must be non-empty")
    stop = np.random.default_rng(seed).choice(participants, size=n_stop, replace=False)
    return np.isin(pids, stop)


def positive_iauc(curve, baseline):
    """
    Positive incremental area under the curve over 0-120 min, in mmol*h/L.

    The curve starts with the baseline point at t = 0, then the 8 values at +15 ... +120 min.
    Only area above the baseline counts. Where a linear segment crosses the baseline, the exact
    crossing point is used, so only the positive part of that segment is integrated.

    Args:
        curve (np.ndarray): (n, N_HORIZONS) absolute glucose at +15 ... +120 min.
        baseline (np.ndarray): (n,) or (n, 1) pre-meal baseline glucose (past-only).
    """
    baseline = np.asarray(baseline, dtype=float).reshape(-1, 1)
    inc = np.concatenate([np.zeros_like(baseline), np.asarray(curve, dtype=float) - baseline], axis=1)
    a, b = inc[:, :-1], inc[:, 1:]        # increments at the start and end of each segment
    h = STEP_S / 3600.0                   # segment width in hours

    both_pos = (a >= 0) & (b >= 0)
    up = (a < 0) & (b > 0)                # crosses upwards: positive triangle at the end
    down = (a > 0) & (b < 0)              # crosses downwards: positive triangle at the start

    area = np.zeros_like(a)
    area[both_pos] = (a[both_pos] + b[both_pos]) / 2 * h
    area[up] = b[up] ** 2 / (b[up] - a[up]) * h / 2
    area[down] = a[down] ** 2 / (a[down] - b[down]) * h / 2
    return area.sum(axis=1)


#--------------------- Combined Meal CGM helper ---------------------
def anchor_gaps(food_windows, meal_ids):
    """Gap between the meal and its anchor reading, scaled to [0, 1] by MAX_GAP_SIZE.
    Aligned with meal_ids. Both times are in the past, so there is no leakage."""
    gaps = [food_windows[m]['anchor_gap_s'] for m in meal_ids]
    return np.array(gaps, dtype=np.float32) / MAX_GAP_SIZE


def participant_cgm_history_features(glucose, participant_ids, anchor_times_s):
    """Summarise CGM mean and variability in the 24h and 7d before each anchor."""
    participant_ids = np.asarray(participant_ids)
    anchor_times_s = np.asarray(anchor_times_s, dtype=np.float64).reshape(-1)
    if len(participant_ids) != len(anchor_times_s):
        raise ValueError("participant_cgm_history_features: ids and anchors must align")
    if not {'participant_id', 'time_s', 'glucose_mmol_L'}.issubset(glucose.columns):
        raise ValueError("participant_cgm_history_features: glucose columns are missing")

    glucose = glucose[['participant_id', 'time_s', 'glucose_mmol_L']].reset_index(drop=True)
    times = pd.to_numeric(glucose['time_s']).to_numpy(dtype=np.float64)
    values = pd.to_numeric(glucose['glucose_mmol_L']).to_numpy(dtype=np.float64)
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        raise ValueError("participant_cgm_history_features: CGM times and values must be finite")
    if not np.isfinite(anchor_times_s).all():
        raise ValueError("participant_cgm_history_features: anchor times must be finite")

    readings_by_participant = {}
    for participant_id, group in glucose.groupby('participant_id', sort=False):
        group_indices = group.index.to_numpy()
        participant_times = times[group_indices]
        participant_values = values[group_indices]
        order = np.argsort(participant_times)
        readings_by_participant[participant_id] = (
            participant_times[order],
            participant_values[order],
        )

    features = np.empty((len(participant_ids), 4), dtype=np.float32)
    history_windows_s = (24 * 60 * 60, 7 * 24 * 60 * 60)
    for participant_id in np.unique(participant_ids):
        if participant_id not in readings_by_participant:
            raise ValueError("participant_cgm_history_features: missing participant CGM data")
        row_indices = np.flatnonzero(participant_ids == participant_id)
        participant_times, participant_values = readings_by_participant[participant_id]

        for row_index in row_indices:
            anchor = anchor_times_s[row_index]
            end = np.searchsorted(participant_times, anchor, side='right')
            for window_index, window_s in enumerate(history_windows_s):
                start = np.searchsorted(
                    participant_times, anchor - window_s, side='left'
                )
                history = participant_values[start:end]
                if len(history) < 2:
                    raise ValueError(
                        "participant_cgm_history_features: fewer than two past "
                        f"readings in the {window_s}s window"
                    )
                feature_start = 2 * window_index
                features[row_index, feature_start] = history.mean()
                features[row_index, feature_start + 1] = history.std()
    return features