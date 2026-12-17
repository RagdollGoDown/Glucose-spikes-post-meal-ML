# Agent instructions

Research project (EPFL CS-433): predict post-meal glucose (+15 ... +120 min) from
CGM history and meal nutrients, comparing persistence, ridge, boosting and a
compact Transformer (plus an MLP). Code lives in `src/`: `data.py`, `models.py`,
`evaluate.py` and `early_stopping.py` hold the pipeline; `main.py` is the
train/validation runner; the report results come from the cross-validation
notebooks `model_data_comparison.ipynb` and `iauc_comparison.ipynb`, and the report
figures from `plot_cv_comparison.py`. Run the notebooks and `main.py` from `src/`, in
the `glucose` conda environment. The data folder is `transformer_data/` at the repo
root.

## Decision log

Any change that can affect results or their interpretation must be recorded in
`DECISIONS.md`. That covers which examples are kept, cleaning, features, targets,
splits, training setup and evaluation. Pure refactors and cosmetic changes don't
need an entry.

- Add the entry in the same change as the code, using the template in `DECISIONS.md`.
- Include measured evidence when you have it (before/after numbers, counts). Never
  invent numbers. If the impact wasn't measured, say so.
- Entries are proposals until a team member reviews them. Point them out in your
  summary so the human can confirm or edit.
- Never delete or rewrite an old entry's conclusion. Mark it `Superseded by D-xxx`
  and add a new entry instead.
- If a discussion leaves a question undecided, add it under "Open questions".

## Data and evaluation rules (from `transformer_data/README.txt`)

- `transformer_data/` is sensitive pseudonymised data: never commit it, upload it
  to external services, or copy participant-level records outside this machine.
- Inputs may only use information available at meal time: no future glucose,
  later meals or response-derived predictors.
- Develop on Cohort B `train` / `validation` only. Cohort C
  (`exploratory_transfer`) is evaluated once the pipeline is frozen; never tune
  or select models on it.
- Compare models on the same eligible meals and participants.

## Results hygiene

- The saved outputs of `model_data_comparison.ipynb` and `iauc_comparison.ipynb` are
  the evidence for the report numbers: do not rerun or overwrite them during
  experiments; work on a copy of the notebook instead.
- Report results together with the commit they came from.
