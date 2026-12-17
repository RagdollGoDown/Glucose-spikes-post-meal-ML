# Predicting post-meal glucose from CGM history and meal nutrients

EPFL CS-433 Machine Learning, Project 2.

We predict a person's glucose at +15, +30, ..., +120 min after a meal, using only
information available at meal time: the previous 12 h of continuous glucose monitor
(CGM) readings, the nutrients of the current meal and of earlier meals in the last
12 h, and the meal's clock time. We compare a persistence baseline, ridge regression,
gradient boosting, an MLP and a compact Transformer, each on three input sets:
CGM only, food only, and both combined.

> [!CAUTION]
> **The data is private and is not in this repository.** `transformer_data/` holds
> pseudonymised participant records. Never commit it, upload it, or share
> participant-level outputs (plots of one person's glucose, per-meal predictions).

## Repository layout

```
.
├── README.md
├── DECISIONS.md            # decision log: every choice that affects results, with evidence
├── AGENTS.md / CLAUDE.md   # instructions for AI coding assistants (see the report's AI-usage appendix)
├── requirements.txt
├── transformer_data/       # the data (not distributed, git-ignored)
└── src/
    ├── data.py             # loading, meal grouping, CGM windows, targets, meal tokens, normalisation
    ├── models.py           # persistence, mean, ridge, boosting, MLP and Transformer models
    ├── early_stopping.py   # early stopping with best-weight restore
    ├── evaluate.py         # RMSE / MAE per horizon, participant-bootstrap CIs, paired comparisons
    ├── main.py             # trains every model on train, scores on validation, saves predictions
    ├── plot_results.py     # figures built from main.py logs
    ├── plot_cv_comparison.py         # figures built from the cross-validation results (figures_cv/)
    ├── model_data_comparison.ipynb   # main experiment: grouped cross-validation (report results)
    ├── iauc_comparison.ipynb         # positive iAUC: predicted directly vs derived from the curve
    ├── parameter_tuning.ipynb        # Optuna search for the combined Transformer
    ├── plot_results.ipynb            # notebook front-end to plot_results.py
    ├── study_data.ipynb              # exploratory data analysis (nutrient and iAUC distributions)
    └── figures*/                     # generated figures
```

## Setup

The code was run in a conda environment named `glucose`:

```bash
conda create -n glucose python
conda activate glucose
pip install -r requirements.txt
```

A GPU is used when available (CUDA); everything also runs on CPU, more slowly.

### Data

The data was provided by the lab hosting this project, the
[Digital Epidemiology Lab](https://www.digitalepidemiologylab.org/). It is not public and is not
distributed with this repository.

Place the data folder (not distributed) at the repository root as `transformer_data/`,
containing `glucose.csv`, `food.csv` and `metadata.csv`. Every script and notebook reads
it from there; the folder is git-ignored. Run the notebooks with `src/` as the working
directory (`model_data_comparison.ipynb` and `iauc_comparison.ipynb` also work from the
repository root).

`data.load_data` keeps Cohort B only: Cohort C participants are dropped when the data
is loaded.

## Reproducing the results

### Main results (report figures and tables)

Open `src/model_data_comparison.ipynb` and run it from top to bottom. It:

1. builds one example per eligible meal from the **Cohort B training participants only**
   (684 participants, 49,417 meals); the validation participants are not used here;
2. runs 3-fold `GroupKFold` cross-validation by participant, so no participant is in
   both the fitting and the held-out fold. Inside each fold, 10% of the fitting
   participants are held out for Transformer early stopping. All scalers are fitted on
   the fitting participants only;
3. trains every model and input set in the `EXPERIMENTS` list (persistence, ridge,
   boosting, MLP and Transformer on CGM only, food only and combined inputs, plus the
   participant CGM summaries, tuned-candidate, MLP-head and recent-CGM variants).
   Transformers use seeds 42, 43 and 44;
4. reports out-of-fold RMSE per horizon and averaged over the eight horizons, with
   95% participant-bootstrap confidence intervals and paired comparisons on the same
   meals.

Training setup: Adam, learning rate 1e-3, batch size 512, dropout 0.1, at most 40 epochs.
Transformers stop early with patience 5 and keep their best weights.

### Positive iAUC: direct vs curve-derived

`src/iauc_comparison.ipynb` asks whether the positive iAUC (0-120 min, mmol*h/L) is
predicted better by a model trained to output it directly, or by computing it from the
model's predicted glucose curve. It uses the same meals, folds and early-stopping split as
`model_data_comparison.ipynb`, for ridge, boosting and the combined Transformer, and
reports MAE with 95% participant-bootstrap intervals and paired direct-minus-curve
differences. Its last cell checks that the curve models reproduce the RMSE of the saved
comparison run. It writes `src/figures_cv/cv_iauc_direct_vs_curve.png` and `.pdf`.

### Report figures

The figures in `src/figures_cv/` were made for the report. Apart from the iAUC figure
above, they are drawn by `src/plot_cv_comparison.py` from the saved results of
`model_data_comparison.ipynb`, without retraining:

- `cv_rmse_by_horizon_transformer.png`: RMSE per horizon of the Transformer on each
  input set, with persistence as reference;
- `cv_mean_rmse_by_model.png`: mean RMSE per model and input set;
- `cv_transformer_refinements.png` / `.pdf`: paired differences for the Transformer
  refinements (tuned parameters, MLP head, recent-glucose features, seed ensemble).

The script reads summary tables (`rmse_by_horizon.csv`, `cv_summary.csv`,
`cv_summary_mlp_rerun.csv`) from `results/model_data_comparison/`. These were extracted
from the notebook's saved outputs and are not in the repository (`results/` is
git-ignored). The MLP with participant CGM summaries comes from a separate rerun
(see D-038 in `DECISIONS.md`). The paired differences in the refinements figure are
written into the script. With the tables in place, run from the repository root:

```bash
python src/plot_cv_comparison.py
```

### Hyperparameter search

`src/parameter_tuning.ipynb` runs an Optuna search (50 trials) for the combined
Transformer. Its objective is RMSE on the Cohort B **validation** participants, which are
used for nothing else. The best configuration is evaluated in
`model_data_comparison.ipynb` as `transformer_tuned_candidate`.

### Train/validation runner and figures

`src/main.py` trains every model on the training split, scores it on the validation
split, prints per-horizon RMSE with confidence intervals and paired comparisons, and
saves predictions to `src/results/` (git-ignored). Models can be switched on or off by
commenting them out in `main()`.

The figures are made with `src/plot_results.ipynb`, run from `src/`:

1. **Settings:** list the `main.py` log files in `LOG_FILES` and choose `OUT_DIR` and
   `METRICS` (`rmse`, `mae`, optionally `mse`).
2. **Run `main.py`** (optional): this cell trains every model and writes a new log. Skip
   it to plot existing logs.
3. Run the remaining cells: the figures are saved to `OUT_DIR` and shown in the notebook.
   They are mean error by model, paired comparisons, error by horizon per model type,
   and iAUC curves.

The plotting functions live in `plot_results.py`. If several logs contain the same
model, the last log given wins.

## Evaluation rules

- Inputs use only information available at meal time: no future glucose, no later meals.
- Models are developed on Cohort B only. Cohort C (`exploratory_transfer`) is held back and
  was not used for training, tuning or model selection.
- All models are compared on the same meals and participants.
- Every change that affects results is logged in [`DECISIONS.md`](DECISIONS.md), with its
  evidence.
