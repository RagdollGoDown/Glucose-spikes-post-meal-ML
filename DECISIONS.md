# Decision log

Decisions that affect results or how they should be read. Newest entries at the
bottom. Entries are never deleted: a replaced decision is marked
`Superseded by D-xxx`.

## Template

```
### D-xxx: <short title>
- Date: YYYY-MM-DD
- Status: Adopted | Superseded by D-xxx | Rejected
- Commit: <hash>
- Decision: what we do now.
- Why: the problem and the alternatives considered.
- Evidence: measured impact (numbers, counts), or "not measured".
```

---

### D-001: Initial pipeline choices
- Date: 2026-11-23 (recorded retroactively)
- Status: Superseded by D-006 (was: Adopted, not yet justified individually)
- Commit: c84c56f
- Decision: one example per food record; 12 h CGM history on a 15-min grid
  (48 steps); targets at +15, +30, ..., +120 min after the meal; each grid point
  needs a real reading within 10 min (`MAX_GAP_S = 600`); 8 core nutrients,
  `log1p` then standardised; glucose expressed relative to the anchor; scaler fit
  on train only; splits by participant from `metadata.csv`.
- Why: starting point suggested by the dataset README.
- Evidence: not measured. Several of these are revisited in the open questions below.

### D-002: History ends at the last reading at or before the meal (causal anchor)
- Date: 2026-11-23
- Status: Superseded by D-006 (code removed; the rule still applies to the new pipeline)
- Commit: b03961a
- Decision: the anchor is the last real CGM reading at or before `meal_time_s`, and
  the history grid ends there. Targets stay at meal time + h, relative to that anchor.
- Why: the history used to end exactly at meal time, interpolated between the
  readings on either side. Readings are every 15 min, so on average 49% of the
  anchor value came from the first post-meal reading. That is future glucose, which
  the dataset rules forbid, and it made every model look better.
- Evidence (Cohort B validation, persistence RMSE in mmol/L):

  | | before | after |
  |---|---|---|
  | Examples (train + val) | 56,153 | 55,558 |
  | +15 min | 0.486 | 0.664 |
  | +30 min | 0.986 | 1.099 |
  | +60 min | 1.243 | 1.290 |
  | +120 min | 1.094 | 1.120 |
  | Mean | 1.050 | 1.118 |

  After the fix, 3 training epochs give mean RMSE ridge 0.805, transformer 0.801.
  Results produced before this change are not comparable to later ones.

### D-003: Skip meals whose last pre-meal reading is over 20 min old
- Date: 2026-11-23
- Status: Superseded by D-006 (code removed; the stale-anchor problem still applies)
- Commit: b03961a
- Decision: `MAX_ANCHOR_AGE_S = 1200`.
- Why: after a CGM gap, the "last reading before the meal" can be hours old and
  would be a wrong anchor. Normal spacing is 900 s (96% of intervals); 99% are
  ≤ 1020 s, so 20 min allows for normal jitter.
- Evidence: not measured separately (part of the 595 examples lost in D-002).

### D-004: Keep targets interpolated at meal time + h
- Date: 2026-11-23
- Status: Superseded by D-006
- Commit: b03961a
- Decision: targets are glucose interpolated at meal time + h, not readings at
  anchor time + h.
- Why: the alternative uses more real readings but makes the meal happen 0–15 min
  after time zero, so the model would also need the anchor age as an input. All
  models share the same targets, so the comparison is fair either way, and glucose
  changes little within 15 min.
- Evidence: 59.6% of history points and 1.9% of targets fall exactly on a real
  reading; with anchor-time targets it would be 84.5%. Impact on RMSE not measured;
  expected to be small and mostly at +15 min.

### D-005: Report results separately for meals followed by another meal within 120 min
- Date: 2026-11-23
- Status: Superseded by D-006
- Commit: never committed (the code was removed in the D-006 rewrite; entry restored
  2026-11-28 from the uncommitted working copy)
- Decision: `load_examples` stores `next_meal_min` (minutes to the participant's
  next food record) for analysis only; it is future information and never a model
  input. `src.evaluate` prints RMSE for all meals, for meals with no other meal
  within 120 min, and for meals with one. The example set is unchanged (55,558).
- Why: the dataset README asks to audit additional meals in the target window, and
  the overall mean hides how they affect each horizon.
- Evidence (Cohort B validation, 3-epoch transformer checkpoint, RMSE mmol/L):
  47.6% of validation meals (46.8% train) have another meal within 120 min.

  | | isolated (3,251) | followed (2,950) |
  |---|---|---|
  | Persistence +15 / +120 / mean | 0.689 / 1.084 / 1.145 | 0.636 / 1.159 / 1.085 |
  | Ridge +15 / +120 / mean | 0.504 / 0.786 / 0.807 | 0.488 / 0.874 / 0.802 |
  | Transformer +15 / +120 / mean | 0.550 / 0.775 / 0.796 | 0.546 / 0.865 / 0.805 |

  Followed meals are about 0.09 mmol/L (~11%) worse at +105/+120 min but better at
  +15 to +60 min, so the means are almost equal. The groups also differ in other
  ways (e.g. meal size or type), so the gap is not purely caused by the next meal.

### D-006: Rewrite the pipeline from scratch
- Date: 2026-11-28
- Status: Adopted
- Commit: pending (on top of e5adf30)
- Decision: `src/models.py`, `src/train.py` and `src/evaluate.py` are removed and
  `src/data.py` is being rewritten, so the team designs each step deliberately.
  D-001 to D-005 describe the previous pipeline and are superseded; the rules in
  D-002 (no post-meal glucose in the inputs) and D-003 (no stale anchor) still
  apply to the new one. New design choices get their own entries when they are
  implemented.
- Why: the previous code was written before its choices were discussed, so they
  were never justified individually (see D-001).
- Evidence: not measured. Results quoted in D-002 to D-005 and in O-3 come from
  the previous pipeline (commits b03961a / e5adf30) and are not reproducible from
  the current tree.

### D-007: Start with absolute glucose, standardised with one train-only scale
- Date: 2026-11-28
- Status: Adopted (planned, not implemented yet)
- Commit: pending
- Decision: history values and targets are absolute glucose (mmol/L), standardised
  with a single mean and standard deviation computed on Cohort B train and applied
  unchanged to validation (and later test / Cohort C). RMSE is reported in mmol/L.
- Why: simplest baseline to implement first. Alternative, to test next: values
  relative to the anchor (last pre-meal reading), so the model predicts the change
  and predicting 0 equals persistence, with the anchor given as a separate input.
  The change is what the task asks for, so the relative version is expected to
  learn more easily; this is not measured yet.
- Evidence: not measured.

### D-008: Core nutrients: clip negatives to 0, log1p, standardise per nutrient
- Date: 2026-11-28
- Status: Adopted (planned, not implemented yet)
- Commit: pending
- Decision: the 7 core nutrients (`energy_kcal_eaten`, `carb_eaten`, `fat_eaten`,
  `protein_eaten`, `fiber_eaten`, `sugar_eaten`, `alcohol_eaten`) have negative
  values clipped to 0, then `log1p`, then are standardised per nutrient with
  Cohort B train mean and standard deviation.
- Why: nutrients are right-skewed (many small meals, few very large ones); `log1p`
  compresses the tail and keeps zeros at 0. Per-nutrient standardisation puts kcal
  and grams on the same scale. Negatives are data errors and break `log1p` below
  -1; clipping keeps the meal instead of dropping it. Alternatives: drop those
  meals, or treat the value as missing with an indicator.
- Evidence: 48 of 91,482 food records have a negative core nutrient (kcal 12, carb
  5, fat 22, protein 16, fiber 8, sugar 13, alcohol 1); no core nutrient is missing.
  Impact on RMSE not measured; expected to be negligible at this count.

### D-009: Transformer input: one glucose value per 15-min token, learned positions
- Date: 2026-11-28
- Status: Adopted (planned, not implemented yet; proposal for team review)
- Commit: pending
- Decision: the 48 CGM tokens are ordered chronologically (slot 0 = 11h45 before
  the anchor, slot 47 = the anchor, the last reading at or before the meal). Each
  token carries one standardised glucose value (D-007), mapped to the model width by
  a linear layer. A learned position vector per slot is added. No mask is needed
  because `is_valid` keeps only meals with all 48 grid points filled. No slope or
  other per-token features (glucose only).
- Why: learned position vectors are one table row per slot, so the numbering is a
  convention and counting forward is chosen for readability; the anchor is always in
  the same slot either way. Glucose only is the simplest input and the one the team
  chose; the slope alternative is not tested.
- Evidence: not measured.

### D-010: Exclude meals whose 11h45 history is incomplete
- Date: 2026-11-28
- Status: Adopted (implemented; proposal for team review)
- Commit: pending
- Decision: a meal gets a history window only if the readings in the 11h45 before
  its anchor pass the `is_valid` rules: at least 2 readings, no gap over 20 min
  between consecutive readings, the first reading at most 20 min after the window
  start, and the last reading (the anchor) in place. Meals failing this are left out
  of `food_windows`, but stay in the per-participant meal tables for prior-meal
  features (O-3).
- Why: the model input is a fixed 48-step history (D-009), so a meal without it has no
  complete input. Padding or masking the missing steps would be a different design
  and is not decided (O-9).
- Evidence (current pipeline, 67,345 dev meals with a valid anchor):
  - History check removed 11,006: interior gap 5,685, first reading more than 20 min
    after the window start 5,180, fewer than 2 readings 141.
  - Target check then removed 692 of the 56,339 meals that passed it: reading after
    the target too late 581, reading before too early 85, no reading after 26.
  - Windows kept: 55,647.
  - Failed anchor check: 57 meals. Cohort C removed: 145 participants.
  - Not measured: whether the start-of-window losses bias the sample towards later
    meals (O-9).

### D-011: Standardise with the statistics of the train windows
- Date: 2026-11-28
- Status: Adopted (implementation pending; proposal for team review)
- Commit: pending
- Decision: one mean and one standard deviation, computed from the history and target
  values of the train-split windows (mmol/L), are applied unchanged to validation
  and any later test set. Predictions are converted back to mmol/L before RMSE is
  computed. This refines D-007, which said "computed on Cohort B train" without
  saying whether that means raw readings or windows.
- Why: the model sees the windows, so the statistics come from the same values. Raw
  train readings were the alternative; they differ slightly because the windows
  cover only valid meals.
- Evidence: not measured. The difference between the two sets of statistics has not
  been computed.

### D-012: Optional early stopping for the combined Transformer
- Date: 2026-12-05
- Status: Superseded by D-013 (was: Proposed; the code was removed before review)
- Commit: never committed
- Decision: `CombinedTransformerModel.fit` can take a validation set. It then
  computes the validation MSE (normalised change target, same as the training loss)
  after every epoch, stops after `patience` epochs (default 10) without improvement,
  and restores the weights of the best epoch (`best_epoch`). Off by default:
  `main.py` still trains a fixed number of epochs; `run_combined_transformer(...,
  early_stopping=True)` turns it on, meant for hyperparameter tuning with Optuna.
- Why: tuning the epoch count as an Optuna parameter wastes trials, because a long
  run already passes through every shorter one. Stopping on the validation loss
  chooses the epoch count in one run and lets Optuna prune bad trials early.
  Caveat: the epoch count is then chosen on Cohort B validation, so validation
  scores of a tuned model are slightly optimistic. Alternatives: a participant-level
  split of train for stopping/tuning, or fixing the epoch count found here
  (`best_epoch`) for the final model.
- Evidence: not measured on the real data. Checked on synthetic data only (stops
  `patience` epochs after the best one and restores it; no change without `val`).

### D-013: Early stopping on a participant-level hold-out from train
- Date: 2026-12-05
- Status: Proposed (for team review)
- Commit: pending
- Decision: the three Transformers (`run_cgm_transformer`, `run_food_transformer`,
  `run_combined_transformer`, each with `stop_ratio=r`) hold out a random share
  `r` of the Cohort B train PARTICIPANTS (`stop_mask` in `data.py`, seed `SEED`), with
  all their meals, as an early-stopping set. The model trains on the other train
  meals, computes the MSE on the hold-out after each epoch (normalised, in the space of
  each model's own training target: absolute glucose for the CGM model, change for the
  others), stops after `patience` epochs without improvement
  (`EarlyStopping`, default 10) and restores the best epoch. `stop_ratio=None` (the
  default, used by `main()`) keeps the fixed number of epochs on all train meals.
- Why: replaces D-012, which stopped on Cohort B validation and so made validation
  scores optimistic. The hold-out is drawn by participant because meals of one person
  are correlated: a per-meal split would make the stopping loss too good. The seed is
  fixed so every Optuna trial uses the same split.
- Consequences: with a hold-out, the Transformers train on fewer meals than ridge and
  boosting, which use all of train. Open: retrain on all of train for `best_epoch`
  epochs for the final model, or report the difference. The normalisation statistics
  still come from all of train, hold-out included (negligible for stopping).
- Evidence: not measured on the real data. Checked on synthetic data only: the split
  keeps participants on one side, stops `patience` epochs after the best epoch and
  restores it; without `stop_ratio` training is unchanged.

### D-014: Direct iAUC Transformer (`combined_iauc_transformer`)
- Date: 2026-12-06
- Status: Proposed (for team review); its training target is changed by D-015
- Commit: 85606ec
- Decision: add `CombinedIAUCTransformerModel`, the combined Transformer (same
  architecture, inputs and training loop) with a head that outputs one value: positive
  iAUC over 0-120 min, standardised with train mean/std (`train_iauc`). It is trained
  separately from the curve model and goes through `_run_iauc`, like the direct-iAUC
  ridge and boosting: denormalised, clipped at 0, scored by `report_iauc` on the same
  validation meals. Loss: MSE on the standardised iAUC, the same as the other models.
- Why: requested by the supervisor. Hypothesis to test: predicting iAUC directly beats
  computing it from the predicted curve (`combined_transformer (curve-derived)`),
  because the loss then matches the reported metric. Against it: the scalar target
  gives one training signal per meal instead of 8, and its distribution is skewed
  (non-negative, many values near 0, long right tail), which MSE handles poorly.
  Alternative considered: a constructor argument for the output size on the existing
  class; a subclass was preferred so the variant is a separate, named model.
- Evidence: not measured on the real data. Checked on random data only: trains and
  returns shape (n, 1).

### D-015: The direct-iAUC Transformer trains on log1p(iAUC)
- Date: 2026-12-06
- Status: Proposed (for team review); the "ridge and boosting keep the raw target"
  part is superseded by D-017
- Commit: pending
- Decision: `run_combined_iauc_transformer` passes `log_target=True` to `_run_iauc`.
  The model is trained (MSE) on `log1p(iAUC)`, standardised with its own train
  mean/std (`train_log_iauc`). Predictions are mapped back with `expm1`, clipped at 0
  and scored in mmol*h/L by `report_iauc`, like every other model. The direct-iAUC
  ridge and boosting keep the raw target (`log_target=False`, the default).
- Why: positive iAUC is right-skewed (train skew 1.77, 15% exactly 0, 99th percentile
  5.5 mmol*h/L), so with MSE a few large spikes dominate the loss. `log1p` brings the
  skew to 0.56 and keeps zeros at 0; it does not remove the pile of zeros. Known cost:
  `expm1` of a mean in log space predicts lower than the mean in mmol*h/L, so
  predictions are biased low. Caveat for comparisons: the Transformer now differs from
  the direct-iAUC ridge/boosting in both model and target scale.
- Evidence: Cohort B validation (6,230 meals), on the flat combined features:
  `combined_iauc_ridge` MAE pooled 0.679 [0.650, 0.712] raw vs 0.635 [0.601, 0.674]
  log1p; bias +0.069 [+0.010, +0.128] raw vs -0.132 [-0.191, -0.073] log1p. Mean model:
  MAE 0.937 vs 0.887, bias +0.036 vs -0.247.
  Transformer (2026-12-06, eb76bfd + uncommitted log1p change, CPU, 20 epochs), on a
  random 500 validation meals (80 participants, seed 42) only: MAE pooled 0.608
  [0.545, 0.684] raw vs 0.591 [0.533, 0.667] log1p; bias -0.141 [-0.229, -0.062] raw
  vs -0.169 [-0.251, -0.093] log1p. Intervals overlap; no paired test was run.

### D-016: Transformers train for 10 epochs by default (was 20)
- Date: 2026-12-06
- Status: Proposed (for team review)
- Commit: pending (branch `feat/iauc-ppg-outputs`)
- Decision: the default `epochs` of `CGMHistTransformerModel.fit`,
  `MealTransformerModel.fit` and `CombinedTransformerModel.fit` (and so
  `CombinedIAUCTransformerModel`) goes from 20 to 10. Fixed count, no early stopping on
  this branch.
- Why: shorter CPU runs for a comparison of the current models (about 20-25 min per
  Transformer at 20 epochs with the earlier, smaller defaults). Cost: the 500-meal iAUC
  runs (D-015) still had a decreasing train loss at epoch 20, so 10 epochs likely
  under-trains the Transformers relative to ridge/boosting.
- Evidence: not measured at 10 epochs.

### D-017: Direct-iAUC ridge and boosting also train on log1p(iAUC)
- Date: 2026-12-09
- Status: Proposed (for team review)
- Commit: pending (branch `feat/log1p-iauc-ridge-boost`)
- Decision: `run_combined_iauc_ridge` and `run_combined_iauc_boost` pass
  `log_target=True` to `_run_iauc`, like the direct-iAUC Transformer (D-015). All three
  direct-iAUC models now share the target scale; they differ only in the model.
- Why: removes the D-015 caveat that the Transformer differed from ridge/boosting in
  both model and target scale. Context: iAUC computed from the predicted curve
  (`positive_iauc` on the curve models) had a lower MAE than the raw-target direct
  ridge/boosting, but the same RMSE. Explanation: MAE is minimised by the median, which
  for the right-skewed iAUC sits well below the mean (validation 0.692 vs 1.079); the
  curve-derived and log1p predictions are lower, so they gain on MAE without being more
  accurate in RMSE. The switch is a target-scale choice that favours the reported
  metric (MAE), not a gain in information.
- Evidence: Cohort B validation, 6,230 meals / 85 participants, flat combined
  features, run on 0402fcf + this change. MAE pooled (participant-balanced), raw vs
  log1p:
  ridge 0.679 [0.650, 0.712] (0.698) vs 0.635 [0.601, 0.674] (0.654);
  boosting 0.629 [0.597, 0.664] (0.648) vs 0.601 [0.566, 0.638] (0.618).
  Bias pooled: ridge +0.069 vs -0.132, boosting +0.029 vs -0.130 (log1p biased low,
  as expected from `expm1` of a log-space mean). RMSE (meal-pooled, no CI): ridge
  0.940 vs 0.943, boosting 0.898 vs 0.904, i.e. slightly worse with log1p. Intervals
  overlap and no paired test was run.

---

## Open questions

O-1 to O-7 were written against the previous pipeline (see D-006); the data facts
in them still hold, but references to code may not.

- **O-1: Other meals in the target window.** 45.6% of food records have another
  record in the next 120 min, so their target includes a response the model
  can't see. Options: flag or count them and report isolated meals separately.
  Required by the dataset README ("audit additional meals in the target window").
  Update 2026-11-23: audit done in D-005. Still open: whether to also train and/or
  evaluate on isolated meals only (a cleaner "response to this meal" target, but it
  changes the example set and halves it).
- **O-2: Meal grouping.** 5% of records come less than 35 min after the previous
  one and may be parts of one meal (drink, dessert). Need a merge rule, e.g. merge
  records within 30 min, before O-3.
  Update 2026-11-23: no two food records of a participant are less than 30.0 min
  apart, so the upstream export seems to already merge food logged within ~30 min
  (`combined_name` holds lists of foods). Open: is 30 min the right window, or
  should records up to e.g. 45 min apart be merged (starter and dessert)? Confirm
  with the supervisor.
- **O-3: Prior-meal features.** Proposed: time since the previous meal, its carbs
  and kcal, and total carbs/kcal in the last 2–4 h, added to the meal features so
  that ridge and the transformer get the same information. Later option: nutrient
  channels in the CGM history. Assumption to state: past meals are known at the
  time of the current meal (submission times are unavailable).
  Interim results (2026-11-23, previous pipeline, seed 0 only, see
  `notes/2026-11-23-session.md`): mean validation RMSE ridge A 0.805 / B 0.795 /
  C 0.792 / D 0.790, transformer A 0.786 / B 0.766 / C 0.768 / D 0.769. Not decided.
  Update 2026-11-28: prior meals contribute only their nutrients and time, never
  their glucose (a prior meal's post-meal CGM can extend past the current meal).
  Prior meals come from all food records, including meals whose own CGM window is
  unusable.
- **O-4: Nutrient cleaning.** Negative values in 5–25 records per core nutrient
  (76 for salt) are currently clipped to 0; 4,905 records have 0 kcal, and the
  README warns zeros may be earlier filling, not real absence.
  Update 2026-11-28: negatives decided in D-008 (clip to 0). Zeros kept for now: of
  the 4,905 zero-kcal records, 4,886 also have 0 carbs, fat and protein, and 4,858
  have a positive eaten quantity. Asked the supervisor (`notes/supervisor_questions.md`).
- **O-5: Timestamp disagreements.** 478 records have
  `local_time_disagreement_minutes` ≠ 0 (60 or 540 min). Drop them or align them
  deliberately. Overall alignment looks right: the mean glucose curve is flat
  before the meal and peaks at +45 min.
  Update 2026-11-28: of 91,482 records, 91,004 have disagreement 0 and 478 do not.
  All non-zero values are whole hours: +60 (181), −60 (83), +540 (136), +420 (43),
  +360 (16), +300 (12), −120 (7), consistent with DST or time-zone shifts (e.g.
  travel). `timestamp_parse_failed` and `reported_timestamp_parse_failed` are False
  for every record. Kept for now; ask the supervisor which time is the true eating
  time for these records.
- **O-6: Anchor age as a feature.** Minutes between the last reading and the meal
  (0–15) could help at +15 min, where ridge (0.496) currently beats the
  transformer (0.548).
- **O-7: Training setup.** The checkpoint stores no model hyperparameters, the
  last epoch is saved rather than the best validation epoch, and the logged
  train loss is from the last mini-batch only.
- **O-8: Target timing.** (2026-11-28) Planned: targets are glucose interpolated at
  meal time + 15 ... 120 min, valid only if every target time has a real reading on
  each side at most 20 min apart. Alternative: the next 8 readings after the meal,
  which makes "+15" anywhere in +1 ... +15 min. To confirm with the supervisor
  (`notes/supervisor_questions.md`).
- **O-9: Incomplete 11h45 history.** D-010 excludes 11,006 of 67,345 meals with a
  valid anchor, mostly for an interior gap over 20 min (5,685) or a first reading
  more than 20 min after the window start (5,180). The start-of-window losses may
  cluster at the start of each recording (not yet checked). Questions for the
  supervisor:
  1. Can an interior gap be bridged (interpolated, or masked in the model) instead of
     dropping the meal? Affects 5,685 meals.
  2. Must the history cover the full 11h45, or can a meal be kept with a shorter
     history, its missing steps padded and masked? Affects 5,180 meals (first reading
     too late); 141 more have fewer than 2 readings in the window.
- **O-10: iAUC target scale.** (2026-12-06) The direct-iAUC models (D-014) train with
  MSE on standardised positive iAUC, which is non-negative, often near 0 and
  right-skewed, so a few large spikes dominate the loss. Options: train on
  `log1p(iAUC)`, or use a different loss. Not yet decided or measured.
  Update 2026-12-06: the direct-iAUC Transformer uses `log1p` (D-015). Still open:
  whether ridge/boosting should use it too, and whether to correct the low bias.
