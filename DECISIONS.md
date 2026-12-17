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
- Status: Proposed (for team review)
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

### D-017: Seed argument for the Transformer runners; tuning averages 2 seeds
- Date: 2026-12-06
- Status: Proposed (for team review). Amends D-013 (early stopping on a train
  hold-out), whose entry is not yet committed (in a stash on `tune-params`).
- Commit: pending (branch `tune-params`)
- Decision: `set_seed`, `fit_predict`, `_run_cgm`, `_run_food` and the three
  Transformer runners take `seed=SEED`. The seed sets initialisation and batch order
  only: the early-stopping hold-out (`_early_stopping_split`) always uses the fixed
  `SEED`, so every trial and seed stops on the same participants. In
  `parameter_tuning.ipynb`, each Optuna trial trains the combined Transformer with seeds
  42 and 43 and returns the mean validation RMSE (50 trials).
- Why: in the first Optuna study (100 trials, one seed), near-identical configurations
  differed by up to about 0.008 mmol/L mean RMSE (best trial 0.7424; trials 68, 93, 94,
  96, same architecture and batch size, 0.750-0.753), while the 10 best trials were within
  0.002. With one seed, the best trial is largely a lucky draw. Averaging seeds reduces
  that noise; keeping the split fixed means the seed spread measures initialisation only.
  Defaults are unchanged, so `main()` gives the same results.
- Caveat: the objective is still Cohort B validation RMSE, so the tuned score is
  optimistic, and validation was already used to narrow the search space after study 1.
- Evidence: synthetic data only (1 epoch): same seed gives identical predictions, seed 43
  differs, default equals seed 42. Seed spread on the real data not measured yet.

### D-017b: Internal participant-level comparisons for model and input changes
- Date: 2026-12-09
- Status: Proposed (for team review)
- Note: numbered D-017 until 2026-12-16, which duplicated the seed entry above;
  renamed D-017b when the merge conflict was resolved. Content unchanged.
- Commit: pending
- Decision: use `src/model_data_comparison.ipynb` to screen model heads, target
  scaling, and past-only CGM summary features with grouped cross-validation on
  Cohort B train. Keep all meals from a participant in one fold; fit scalers on
  the fold's fitting participants; use a separate participant hold-out inside
  each outer training fold for Transformer early stopping. Do not tune on Cohort B
  validation or Cohort C. Evaluate the selected approach on Cohort B validation
  only after freezing the experiment design.
- Why: repeated hyperparameter selection on the same validation split can
  overfit its score and does not establish that a model or feature change
  generalises to new participants. The experiment compares simple baselines and
  targeted modifications before attempting a larger search.
- Evidence: not measured; the notebook is an experiment protocol, not a result.

### D-018: Retain the current Transformer pending a multi-seed ensemble check
- Date: 2026-12-09
- Status: Superseded by D-019
- Commit: pending
- Decision: do not adopt the tested CGM summary, output-head, or shared-target-scale
  variants yet. Repeat the current Transformer with three seeds on the same
  participant-level folds and compare the mean single-seed score with the
  out-of-fold prediction ensemble.
- Why: this is the best-performing tested variant; the other changes did not
  improve its pooled mean RMSE in the initial screen. The initial result used one
  seed, so it is not sufficient to rule out seed variance or a useful ensemble.
- Evidence: Cohort B train, 3 participant-level folds, one seed:
  current Transformer mean pooled RMSE 0.7892 mmol/L and participant-balanced
  RMSE 0.7667. CGM summaries 0.7925 / 0.7684; cumulative head 0.7930 / 0.7697;
  MLP head 0.7931 / 0.7705; shared target scale 0.7935 / 0.7700. Each variant
  was worse than the current Transformer in all three folds. The ensemble result
  was not measured when this entry was written.

### D-019: Three-seed ensemble improves internal-CV RMSE
- Date: 2026-12-09
- Status: Proposed (for team review)
- Commit: pending
- Decision: retain the current combined Transformer architecture and test the
  average of three independently seeded models as the leading candidate. Do not
  yet treat it as the final result: confirm the paired participant-bootstrap
  interval, then evaluate once on Cohort B validation after freezing the setup.
- Why: the three-seed out-of-fold ensemble reduced error in each of the three
  participant-held-out folds, while the tested head and target-scaling variants
  did not show a consistent improvement.
- Evidence: Cohort B train, 3 participant-level folds, seeds 42/43/44:
  mean pooled RMSE was 0.7836 mmol/L for the ensemble versus 0.7925 for the
  mean single-seed score (difference -0.0088). The fold-wise paired differences
  were -0.0081, -0.0095, and -0.0090 mmol/L. Participant-balanced RMSE was
  0.7603 versus 0.7690. The ensemble improved RMSE at all eight horizons.
  A participant-bootstrap interval has not yet been computed.

### D-020: Bootstrap and extend the ensemble-size comparison
- Date: 2026-12-09
- Status: Superseded by D-022
- Commit: pending
- Decision: in `src/model_data_comparison.ipynb`, compare the current Transformer
  using 3 and 5 seeds, test a 3-seed ensemble with the CGM summaries, and report
  paired participant-bootstrap intervals from out-of-fold predictions. Keep the
  outer folds and early-stopping participants fixed; do not score Cohort B
  validation or use Cohort C during this screening.
- Why: the 3-seed ensemble improved pooled RMSE on all three folds, but its
  uncertainty and the value of additional seeds or CGM summaries have not been
  measured. Resampling participants preserves within-participant meal dependence.
- Evidence: not measured; the follow-up experiment is specified but has not run.

### D-021: Cross-validate the validation-tuned Transformer candidate
- Date: 2026-12-09
- Status: Superseded by D-022
- Commit: pending
- Decision: add the best parameter set from the 50-trial Cohort B validation
  sweep as a fixed candidate in `src/model_data_comparison.ipynb`
  (`lr=0.00113113924`, `dropout=0.1664528267`, 16 heads, hidden size 128,
  4 layers). Compare its 3-seed out-of-fold ensemble against the current
  Transformer on the same Cohort B train participant folds. Do not treat the
  earlier 0.7428 validation score as an unbiased estimate, and do not use
  Cohort B validation or Cohort C for this screening.
- Why: the tuned configuration has not been evaluated on the same
  participant-held-out folds as the current model. This check can show whether
  its apparent advantage carries to unseen participants under a comparable
  training protocol; it does not undo the fact that its parameters were
  selected on the validation split.
- Evidence: not measured; the comparison has been added but not run.

### D-022: Keep the current ensemble pending a stronger RMSE improvement
- Date: 2026-12-09
- Status: Superseded by D-024
- Commit: pending
- Decision: keep the current combined Transformer as the reference. The
  validation-tuned candidate, 5-seed ensemble, and CGM-summary ensemble do not
  show a statistically clear improvement over the 3-seed current-model ensemble.
- Why: all candidates were compared on the same Cohort B train participant
  folds, and participant-bootstrap intervals quantify uncertainty in paired
  out-of-fold predictions. The tuned candidate is a useful diagnostic but its
  best parameters were originally selected on Cohort B validation.
- Evidence: Cohort B train, 3 participant folds, seeds 42/43/44. Current 3-seed
  ensemble mean RMSE was 0.783644 mmol/L; tuned candidate was 0.782555
  (paired delta -0.001089, 95% participant-bootstrap CI [-0.002315, 0.000184]).
  The candidate improved 2/3 fold means and all eight horizon means, but the
  pooled interval includes zero. Participant-balanced delta was -0.001258
  (95% CI [-0.002453, 0.000008]). Five versus three seeds had delta +0.000168
  (95% CI [-0.000407, 0.000748]); CGM summaries versus current had delta
  -0.000251 (95% CI [-0.001658, 0.001270]). These latter intervals also include
  zero.

### D-023: Test an RMSE-aligned loss and diagnose later-meal interference
- Date: 2026-12-09
- Status: Superseded by D-024
- Commit: pending
- Decision: add an optional mean-per-horizon-RMSE training objective to the
  combined Transformer and compare it with the unchanged MSE objective using
  grouped folds on Cohort B train. Add a same-architecture CGM-only ablation to
  measure whether meal tokens help. Also report out-of-fold RMSE for meals with
  and without a later meal within 120 minutes, using that future-meal flag only
  for diagnosis and never as an input.
- Why: the reported metric is mean RMSE in mmol/L, while the current model uses
  MSE on separately standardised targets. The later meal can affect the target
  but is unavailable at prediction time; subgroup errors may reveal how much
  this limits achievable performance at longer horizons.
- Evidence: not measured; the objective, ablation, and diagnostic have been
  added but not run.

### D-024: Retain the combined Transformer and current MSE objective
- Date: 2026-12-09
- Status: Proposed (for team review)
- Commit: pending
- Decision: keep the combined food+CGM Transformer with the current MSE
  objective and three-seed ensemble as the reference. Do not adopt the
  RMSE-objective variant based on this run. Keep the validation-tuned candidate
  as an exploratory alternative, not a proven improvement. Treat the
  later-meal subgroup result as a diagnostic, not as a feature or a replacement
  for the all-meal metric.
- Why: removing meal tokens and anchor-gap context substantially worsened
  out-of-fold predictions, while the RMSE-loss run did not improve on the
  current model. A later meal is unavailable at prediction time but can affect
  the 120-minute target.
- Evidence: Cohort B train, three participant folds. The RMSE-loss ensemble
  differed from the current three-seed ensemble by +0.000470 mmol/L
  (95% participant-bootstrap CI [-0.000383, 0.001338]); participant-balanced
  delta was +0.000289 (95% CI [-0.000539, 0.001148]). The CGM-only ablation,
  which also removes anchor-gap context, was worse by +0.100529
  (95% CI [0.095152, 0.105954]); participant-balanced delta was +0.092357
  (95% CI [0.087238, 0.097609]). For the current model, mean RMSE was
  0.783608 on meals with no later meal within 120 minutes (26,221 meals) and
  0.782805 when a later meal was present (23,196 meals), but at +120 min the
  corresponding RMSEs were 0.743561 and 0.848289. The subgroup comparison is
  descriptive and does not establish a causal effect.

### D-025: Plot all out-of-fold model comparisons with participant intervals
- Date: 2026-12-09
- Status: Proposed (for team review)
- Commit: pending
- Decision: add a final horizontal comparison plot to
  `src/model_data_comparison.ipynb` for all baselines and tested Transformer
  variants. Show mean RMSE over the eight horizons with 95% participant-bootstrap
  intervals, calculated from out-of-fold predictions on the same Cohort B train
  meals. Cache baseline predictions as well as Transformer predictions so the
  plot uses the same resampling method for every model.
- Why: a single view makes score differences and their uncertainty easier to
  compare than separate tables; resampling participants preserves within-person
  meal dependence.
- Evidence: not measured; the plot is added but needs a full notebook rerun.

### D-026: Focus follow-up experiments on blending, history, and food features
- Date: 2026-12-09
- Status: Superseded by D-033
- Commit: pending
- Decision: retire the tuned-parameter, alternate-head, alternate-loss,
  shared-scale, CGM-only, CGM-summary, and five-seed experiments from the next
  active comparison. Their measured paired differences did not establish
  improvements: the tuned candidate was -0.001089 mmol/L (95% CI
  [-0.002315, 0.000184]), RMSE loss was +0.000470 ([-0.000383, 0.001338]),
  CGM summaries were -0.000251 ([-0.001658, 0.001270]), and five versus three
  seeds was +0.000168 ([-0.000407, 0.000748]). Keep the three-seed combined
  Transformer as the reference.
- Decision: add a focused Cohort B train experiment runner. It selects a
  Transformer/boosting blend weight from inner participant-grouped OOF
  predictions on a 0.00-0.50 grid, then scores that weight only on outer
  held-out participants. It also compares the last 16 CGM samples on the same
  eligible meals, tests fold-local boosting features (linear carbs, clipped net
  carbs, sugar-to-carb ratio, portion grams with a missingness flag, and
  max-128 TF-IDF word/bigram features from the current meal name), reports a
  participant learning curve, and audits eligibility under a 4-hour
  (17-sample) history without changing the default history rule.
- Why: these tests target complementary model errors, whether older CGM history
  is useful, whether additional training participants may be available, and
  whether richer meal information helps. The nested blend avoids choosing and
  scoring its weight on the same OOF participants.
- Evidence: the new experiments have not been run. The data dictionary does not
  establish questionnaire timing or food-group encodings; these are excluded
  until confirmed. Food names and portion amounts use the same meal-time
  availability assumption already made for annotated nutrients.

### D-027: Test classifier-gated experts for positive iAUC responses
- Date: 2026-12-09
- Status: Superseded by D-028
- Commit: pending
- Decision: add an experimental two-stage model to the participant-grouped
  Cohort B train comparison. Define the response class as positive iAUC > 0;
  fit a logistic classifier and separate ridge curve regressors for positive
  and zero iAUC examples within each training fold. Blend the two curve
  predictions using the classifier's predicted positive-response probability.
  Train the classifier only on features available at meal time and label it
  using training-fold outcomes. Score every held-out meal, without filtering
  on its observed iAUC, and include the model in the final all-model plot.
- Why: about one fifth of observed iAUCs are reported to be zero after negative
  incremental areas are clipped. The classifier tests whether the positive-iAUC
  and zero-iAUC curves benefit from separate experts, without using future CGM
  to decide which held-out meals count. Probability blending avoids an arbitrary
  hard classification threshold.
- Evidence: not measured; this experiment has been added but needs a notebook
  rerun. No result or change in model quality is claimed.

### D-028: Hard classifier selection before positive-iAUC curve regression
- Date: 2026-12-11
- Status: Superseded by D-031
- Commit: pending
- Decision: replace the probability blend in D-027 with a two-stage model.
  Train the meal-time logistic classifier on each training fold's positive
  iAUC labels, then fit the curve ridge regressor only on training meals with
  positive iAUC. At inference, use a 0.5 classifier threshold: predict the
  regressed curve for selected meals and a flat baseline curve for meals
  classified as non-positive. Retain every held-out meal in the overall
  evaluation and report classifier coverage, precision, recall and ROC AUC.
- Why: the requested experiment is to restrict the response regressor to
  typical positive-iAUC cases. A hard threshold implements that selection,
  while the baseline fallback keeps scoring defined for all meals without
  looking at their observed future iAUC.
- Evidence: not measured for this hard-selection variant. The previous soft
  blend's saved notebook output showed 85.2% positive labels, ROC AUC 0.882,
  and mean curve RMSE 0.824798 mmol/L; this result does not measure D-028 and
  is retained only as historical context. The notebook must be rerun before
  assessing the new variant.

### D-029: Add past-only participant CGM context
- Date: 2026-12-11
- Status: Proposed (for team review)
- Commit: pending
- Decision: test fold-local standardised mean and standard deviation of CGM
  readings in the 24 hours and 7 days ending at each meal's pre-meal anchor.
  Add these four features to the current-meal token for ridge, boosting and
  combined Transformer ablations, and compare them on the same participant-
  grouped Cohort B train folds and eligible meals as the existing models.
  Calculate summaries from readings at or before the anchor only. Do not add
  age/BMI until baseline availability and measurement timing are confirmed;
  HbA1c is not in the released metadata.
- Why: longer-term glucose level and variability may provide useful
  participant context beyond the current 11h45 CGM window. The features use
  only past CGM rather than future-derived post-meal response labels.
- Evidence: focused Cohort B train CV, 49,417 meals / 684 participants, 3
  participant-grouped folds, seeds 42/43/44. The current Transformer scored
  0.783824 mmol/L mean RMSE; adding the history summaries scored 0.759654.
  Paired difference (history minus current) was -0.024171 mmol/L
  (95% participant-bootstrap CI [-0.028828, -0.019905]); all eight horizon
  RMSEs improved. Ridge and boosting feature ablations are in the notebook
  but have not yet been measured. The full notebook should be rerun to
  regenerate its comparison table and plot.

### D-030: Test participant-relative glucose context
- Date: 2026-12-11
- Status: Rejected (for team review)
- Commit: pending
- Decision: do not adopt the two tested context contrasts in the 24h/7d
  CGM-history Transformer: pre-meal glucose minus the participant's 7-day
  CGM mean, and 24h CGM standard deviation minus 7-day CGM standard deviation.
  Keep the comparison in the notebook as a measured ablation.
- Why: absolute history averages and variability improved the current
  Transformer in the focused screen; relative features may make deviations
  from a participant's own recent baseline easier to learn.
- Evidence: paired Cohort B train comparison on the same 49,417 meals and 684
  participants, using 3 participant-grouped folds and seeds 42/43/44. The
  four-feature history Transformer scored 0.759654 mmol/L mean RMSE; adding
  both contrasts scored 0.762416. The paired change was +0.002763 mmol/L
  (95% participant-bootstrap CI [+0.000944, +0.004351]); all eight horizons
  worsened. These contrasts were therefore not retained as an adopted
  improvement.

### D-031: Compare Transformer training on positive-iAUC meals only
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: pending
- Decision: remove classifier-based inference selection. For the primary
  all-meal prediction task, retain training on all examples with past-CGM
  history; positive-iAUC-only training is not a replacement because its
  all-meal RMSE is worse. For the requested conditional positive-iAUC analysis,
  choose the history Transformer trained only on positive-iAUC examples. It
  still predicts every held-out example; positive-iAUC-only test RMSE is a
  secondary conditional score, never a filter for the primary all-meal score.
- Why: the research question is whether removing non-positive-iAUC training
  examples improves curve prediction, not whether a classifier can identify
  positive meals at inference. The held-out labels must not determine which
  examples receive predictions or enter the primary score.
- Evidence: paired Cohort B train comparison on 49,417 meals and 684
  participants (42,126, or 85.2%, had positive iAUC), using 3 participant-
  grouped folds and seeds 42/43/44. All-meal RMSE was 0.783824 for the current
  Transformer and 0.820407 when trained only on positive-iAUC meals (paired
  delta +0.036583, 95% participant-bootstrap CI [+0.033006, +0.039899]).
  For the history Transformer, all-meal RMSE was 0.759654 versus 0.792584
  after positive-only training (delta +0.032930, 95% CI [+0.029665, +0.036309]).
  On positive-iAUC held-out meals only, positive-only training did improve
  RMSE: 0.785469 versus 0.796530 for the current Transformer (delta -0.011061,
  95% CI [-0.014018, -0.008450]), and 0.761412 versus 0.771541 for the history
  Transformer (delta -0.010128, 95% CI [-0.012164, -0.008197]). Thus it helps
  the conditional positive-response task but harms the all-meal task. Saved
  notebook outputs were cleared after changing the experiment list; rerun the
  notebook to regenerate the complete comparison plot and diagnostics.

### D-032: Retire four Transformer ablations from the active comparison
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: pending
- Decision: remove the participant-relative context variant, RMSE-aligned loss,
  cumulative output head, and shared target-scale variant from the active
  notebook experiment list and final plot. Keep their historical results in
  earlier decision entries; retain the linear and MLP heads and per-horizon
  target scaling used by the remaining experiments.
- Why: these variants did not establish a better result than the retained
  Transformer and the user requested a smaller, focused comparison. Removing
  them also removes their now-unused experiment-specific code paths.
- Evidence: no new model training was done for this cleanup. Existing
  comparisons are documented in D-022, D-024, D-026, and D-030. Notebook
  outputs were cleared so the removed variants are not shown in stale tables
  or plots; rerun the notebook to regenerate its current outputs.

### D-033: Record focused blending and boosting experiments
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: pending
- Decision: do not claim a meaningful gain from the nested Transformer/boosting
  blend or the shorter-history Transformer. Keep richer numeric and food-text
  boosting variants as small-gain candidates for team review. Treat the
  learning curve as descriptive and the 4-hour eligibility count as an audit,
  not as evidence that the shorter-history model can use the additional meals.
- Why: these comparisons measure whether complementary errors, richer current-
  meal data, shorter CGM input, or more training participants help, while
  keeping held-out participants separate from feature and blend selection.
- Evidence: Cohort B train, 49,417 meals, 684 participants, 3 participant-
  grouped outer folds and Transformer seeds 42/43/44. OOF RMSE (all meals,
  mmol/L): nested blend 0.782149; full-history Transformer 0.782213; last-16
  Transformer 0.797100; rich numeric boosting 0.807365; rich numeric plus
  food-text boosting 0.806406; baseline boosting 0.808049. Paired participant-
  bootstrap deltas (first minus second; 95% CI): blend vs Transformer
  -0.0001 [-0.0006, +0.0005]; last 16 vs full history +0.0149
  [+0.0112, +0.0196]; rich numeric boosting vs baseline -0.0007
  [-0.0012, -0.0001]; food text vs rich numeric -0.0010
  [-0.0015, -0.0004]. The descriptive boosting learning curve was 0.8212,
  0.8124 and 0.8080 mmol/L using 50%, 75% and 100% of outer-training
  participants. The 4-hour eligibility audit found 57,021 meals, 7,604 more
  than with the 11h45 eligibility rule; the short-history model was scored only
  on the common 49,417 meals. The run used the worktree based on
  `0402fcf98229be9f3df4912736bb35e5d5ecf5c0`; the worktree was modified.

### D-034: Regenerate and document the active model comparison
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: `0402fcf98229be9f3df4912736bb35e5d5ecf5c0` (worktree modified)
- Decision: use the English `src/model_data_comparison.ipynb` as the
  self-contained report for the active Cohort B train comparisons. It documents
  the grouped evaluation protocol, all active model/input variants, horizon
  metrics, participant-balanced scores, participant-bootstrap intervals, and
  the positive-iAUC conditional diagnostic. Retired model variants remain out
  of the active experiment list.
- Why: the previous notebook narrative described historical outputs and pointed
  to a focused runner that was not present in the current worktree. The
  assessment-ready report should explain what is being tested and how to read
  each comparison without implying that validation or Cohort C was used.
- Evidence: all 10 code cells executed locally without errors on 49,417 Cohort B
  train meals from 684 participants; no validation scores were computed. Pooled
  OOF RMSE (mmol/L, 95% participant-bootstrap CI) was 0.759654
  [0.743819, 0.776288] for the history Transformer, 0.781699
  [0.764622, 0.800006] for boosting with participant history, 0.783824
  [0.766880, 0.801641] for the three-seed combined Transformer, and 1.161880
  [1.136389, 1.187810] for persistence. Paired history-feature deltas
  (history-augmented model minus its baseline) were -0.024171 for the
  Transformer (95% CI [-0.028828, -0.019905]), -0.022957 for Ridge
  ([-0.026683, -0.019621]), and -0.026350 for boosting
  ([-0.030141, -0.022807]). The rerun reproduces the positive-only training
  trade-off in D-031; paired deltas and intervals are included in the notebook.
  The worktree was based on the commit above and was uncommitted.

### D-035: Restore supported Transformer heads after the merge
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: `d070a654d00e04b87dbf3d0c19aec607d73c4294` (fix uncommitted)
- Decision: keep `_Head` limited to the supported linear and MLP heads, and
  return the selected head's output directly. Do not retain a cumulative-output
  path; it was retired in D-032.
- Why: the merge removed the `self.cumulative` field while leaving a reference
  to it in `_Head.forward`. That made both supported head types fail at runtime,
  including the MLP-head comparison.
- Evidence: before the fix, direct forward calls for both head types raised
  `AttributeError: '_Head' object has no attribute 'cumulative'`. After the fix,
  one-epoch fit/predict smoke tests passed for both types with finite `(4, 8)`
  outputs. A forward smoke test for the merged metadata Transformer also
  produced finite `(2, 8)` output. No full model retraining was performed after
  the merge; the fix restores the pre-merge behavior for the supported heads.

### D-036: Keep metadata models opt-in until timing is confirmed
- Date: 2026-12-13
- Status: Proposed (for team review)
- Commit: `d070a654d00e04b87dbf3d0c19aec607d73c4294` (change uncommitted)
- Decision: leave the metadata model implementations available, but exclude
  `combined_meta_*` from the default `src/main.py` run until meal-time
  availability is confirmed for age, BMI, recorded gender, and smoking.
- Why: these features are present in the merged metadata pipeline, while their
  measurement timing/availability remains an open question in O-12. The default
  prediction task may use only information available at meal time.
- Evidence: not measured; this gates the experiments and does not change or
  re-score the existing model comparisons.

### D-037: Expand the active comparison across CGM, meal, and combined inputs
- Date: 2026-12-15
- Status: Proposed (for team review)
- Commit: pending
- Decision: add the existing CGM-only, meal-only, and combined MLP baselines to
  `src/model_data_comparison.ipynb`, and compare them with the existing Ridge,
  boosting, and Transformer variants over the same input family. Also add the
  missing CGM-only and meal-only Ridge, boosting, Transformer, and meal-mean
  baselines. Keep direct-iAUC models out because they have a one-number target,
  and keep metadata models out because their meal-time availability remains
  unconfirmed.
- Why: the previous active notebook compared only combined tabular baselines and
  combined Transformers, so it did not measure the contribution of each input
  family or the effect of replacing attention with a feed-forward network.
- Evidence: not measured yet. The notebook must be rerun to produce comparable
  out-of-fold scores; existing saved outputs predate these additions and must
  not be interpreted as results for the expanded comparison.

### D-038: Add the combined MLP with past-participant CGM summaries
- Date: 2026-12-16
- Status: Proposed (for team review)
- Commit: 6b97508 plus an uncommitted notebook change (separate rerun)
- Decision: report a combined MLP with the past-participant CGM summaries of
  D-029 (`combined_mlp_participant_history`: `kind='mlp'`, `input='combined'`,
  `participant_history=True`), so every model type in the input comparison has
  this variant. It was run separately: `EXPERIMENTS` restricted to
  `combined_mlp` and the new variant, no ensembles; folds, seed 42, epochs,
  early-stopping split and scalers unchanged. Figures keep the saved notebook
  value for `combined_mlp` and add only the new variant from the rerun
  (`src/plot_cv_comparison.py`; aggregates in `results/model_data_comparison/`).
- Why: the saved comparison had the summaries for ridge, boosting and the
  Transformer, but not the MLP, so the MLP column was incomplete.
- Evidence: Cohort B train, 3 participant folds (RTX 3070 Laptop, torch
  2.15.0+cu132, scikit-learn 1.9.1). Reproduction check: rerun `combined_mlp`
  fold RMSE 0.7910 / 0.8226 / 0.8178, mean 0.8105, vs saved 0.7935 / 0.8191 /
  0.8219, mean 0.8115. New variant: fold RMSE 0.7662 / 0.7833 / 0.7912, mean CV
  RMSE 0.7803 (fold SD 0.0128), participant-balanced 0.7571. Paired difference
  versus `combined_mlp` from the same rerun: -0.0303 mmol/L (95% participant
  bootstrap CI [-0.0347, -0.0262]); participant-balanced -0.0303
  ([-0.0339, -0.0268]). The figure mixes runs for this one bar; its gap to the
  saved `combined_mlp` (0.0312) is close to the paired difference.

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
- **O-11: Training on positive-iAUC meals only.** Does removing non-positive
  examples from the Transformer training data improve prediction? The iAUC
  filter may be used on each training fold, but never to filter held-out meals
  for the primary RMSE because their future iAUC is unknown at prediction time.
  Report positive-only held-out RMSE as a secondary conditional diagnostic.
  Update 2026-12-13: classifier-based inference selection was not the intended
  experiment; D-031 specifies the direct training-data comparison. The
  positive-only model improves conditional positive-iAUC RMSE but worsens
  all-meal RMSE; keep full training for the primary all-meal task.
- **O-12: Availability and encoding of richer food/participant features.**
  `combined_name` and eaten quantity can be tested locally under the existing
  assumption that meal annotations are available at prediction time. Confirm
  their actual availability with the supervisor. Do not add food-group columns
  until their encodings are confirmed, or questionnaire metadata until its
  collection timing is established. Update 2026-12-11: `metadata.csv` contains
  `age_years` (at study start) and `bmi`, but no HbA1c; questionnaire timing and
  anthropometry semantics remain unconfirmed, so these are excluded from D-029.
  Update 2026-12-13: merge `d070a65` adds `age_years`, `bmi`,
  `gender_recorded`, and `smoking` to `build_metadata_features` and activates
  the `combined_meta_*` models in `src/main.py`. Confirm that all four fields
  are available at meal time before treating these model results as valid for
  the primary task. Following D-036, these models are disabled in the default
  run until availability is confirmed; implementations remain available for
  deliberate future experiments.
- **O-13: Shorter-history eligibility.** The focused experiment audits how many
  additional Cohort B train meals pass a strict 4-hour/17-sample history check
  and tests 16 recent samples on the current eligible meals. Whether to train
  with the newly eligible meals remains open until those results are reviewed;
  comparisons must use the same held-out meals and participants.
- **O-14: Causal residual correction by participant.** The attached exploratory
  output reports mean RMSE changing from 0.777 to 0.766 for meals 5-19, 0.806 to
  0.790 for meals 20-49, and 0.753 to 0.737 for meals 50+, with no change
  (0.838) for meals 0-4. No interval or nested evaluation was supplied. Verify
  that only matured prior-meal residuals are used and select any correction
  strength inside the training folds before treating this as a generalization
  gain.
