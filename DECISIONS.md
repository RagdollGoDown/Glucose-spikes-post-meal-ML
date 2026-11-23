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
- Status: Adopted, not yet justified individually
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
- Status: Adopted
- Commit: pending (on top of c84c56f)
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
- Status: Adopted
- Commit: pending (on top of c84c56f)
- Decision: `MAX_ANCHOR_AGE_S = 1200`.
- Why: after a CGM gap, the "last reading before the meal" can be hours old and
  would be a wrong anchor. Normal spacing is 900 s (96% of intervals); 99% are
  ≤ 1020 s, so 20 min allows for normal jitter.
- Evidence: not measured separately (part of the 595 examples lost in D-002).

### D-004: Keep targets interpolated at meal time + h
- Date: 2026-11-23
- Status: Adopted
- Commit: pending (on top of c84c56f)
- Decision: targets are glucose interpolated at meal time + h, not readings at
  anchor time + h.
- Why: the alternative uses more real readings but makes the meal happen 0–15 min
  after time zero, so the model would also need the anchor age as an input. All
  models share the same targets, so the comparison is fair either way, and glucose
  changes little within 15 min.
- Evidence: 59.6% of history points and 1.9% of targets fall exactly on a real
  reading; with anchor-time targets it would be 84.5%. Impact on RMSE not measured;
  expected to be small and mostly at +15 min.

---

## Open questions

- **O-1: Other meals in the target window.** 45.6% of food records have another
  record in the next 120 min, so their target includes a response the model
  can't see. Options: flag or count them and report isolated meals separately.
  Required by the dataset README ("audit additional meals in the target window").
- **O-2: Meal grouping.** 5% of records come less than 35 min after the previous
  one and may be parts of one meal (drink, dessert). Need a merge rule, e.g. merge
  records within 30 min, before O-3.
- **O-3: Prior-meal features.** Proposed: time since the previous meal, its carbs
  and kcal, and total carbs/kcal in the last 2–4 h, added to the meal features so
  that ridge and the transformer get the same information. Later option: nutrient
  channels in the CGM history. Assumption to state: past meals are known at the
  time of the current meal (submission times are unavailable).
- **O-4: Nutrient cleaning.** Negative values in 5–25 records per core nutrient
  (76 for salt) are currently clipped to 0; 4,905 records have 0 kcal, and the
  README warns zeros may be earlier filling, not real absence.
- **O-5: Timestamp disagreements.** 478 records have
  `local_time_disagreement_minutes` ≠ 0 (60 or 540 min). Drop them or align them
  deliberately. Overall alignment looks right: the mean glucose curve is flat
  before the meal and peaks at +45 min.
- **O-6: Anchor age as a feature.** Minutes between the last reading and the meal
  (0–15) could help at +15 min, where ridge (0.496) currently beats the
  transformer (0.548).
- **O-7: Training setup.** The checkpoint stores no model hyperparameters, the
  last epoch is saved rather than the best validation epoch, and the logged
  train loss is from the last mini-batch only.
