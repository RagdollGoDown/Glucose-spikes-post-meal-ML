"""
Figures from the saved cross-validation results of model_data_comparison.ipynb (commit 6b97508).

Reads the tables extracted from the notebook's saved outputs, so nothing is retrained:
    results/model_data_comparison/rmse_by_horizon.csv   (RMSE per horizon, mean over folds and seeds, 3 decimals)
    results/model_data_comparison/cv_summary.csv        (mean_cv_rmse, sd_across_folds, ..., 4 decimals)
    results/model_data_comparison/cv_summary_mlp_rerun.csv  (separate rerun adding the MLP with past-participant
                                                             CGM summaries, see mlp_rerun_README.txt and D-038)

Usage (from the repo root):
    python src/plot_cv_comparison.py --out src/figures_cv
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# Same colours and style as the main.py figures (importing plot_results also sets the rcParams)
from plot_results import HORIZONS, INPUT_COLOURS, INPUT_LABELS, NEUTRAL, TEXT, TEXT_2, _save

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / 'results' / 'model_data_comparison'

INPUTS = ['food', 'cgm', 'combined']   # input sets in the horizon plot
# Bar plot adds a 4th column: CGM + food + past-participant CGM summaries (24 h / 7 d mean and SD)
BAR_INPUTS = INPUTS + ['history']
BAR_COLOURS = {**INPUT_COLOURS, 'history': '#006b55'}
BAR_LABELS = {**INPUT_LABELS, 'history': 'CGM + food + past CGM summaries'}

# Notebook experiment name for each (model type, input set); None = not run in the notebook
EXPERIMENTS = {
    'ridge':       {'food': 'food_ridge',       'cgm': 'cgm_ridge',       'combined': 'ridge',
                    'history': 'ridge_participant_history'},
    'boosting':    {'food': 'food_boosting',    'cgm': 'cgm_boosting',    'combined': 'boosting',
                    'history': 'boosting_participant_history'},
    'mlp':         {'food': 'food_mlp',         'cgm': 'cgm_mlp',         'combined': 'combined_mlp',
                    'history': 'combined_mlp_participant_history'},   # from the separate rerun
    # transformer_*: single-model scores averaged over seeds, like cgm_/food_transformer
    'transformer': {'food': 'food_transformer', 'cgm': 'cgm_transformer', 'combined': 'transformer_current',
                    'history': 'transformer_participant_history'},
}
FAMILY_LABELS = {'ridge': 'Ridge', 'boosting': 'Boosting', 'mlp': 'MLP', 'transformer': 'Transformer'}

CV_NOTE = 'Cohort B train, 3-fold participant-grouped CV'


def read_table(name):
    """{experiment: {column: float}} from one extracted CSV."""
    with open(RESULTS_DIR / name, newline='') as f:
        return {row.pop('experiment'): {k: float(v) for k, v in row.items()} for row in csv.DictReader(f)}


def read_summary():
    """Saved notebook summary, plus only the models it lacks from the MLP rerun (saved values take priority)."""
    summary = read_table('cv_summary.csv')
    for key, rec in read_table('cv_summary_mlp_rerun.csv').items():
        summary.setdefault(key, rec)
    return summary


def fig_transformer_by_horizon(by_horizon, out):
    """RMSE per horizon: persistence and the Transformer on food only, CGM only, CGM + food."""
    series = [('persistence', 'Persistence (no change)', NEUTRAL, '--')] + [
        (EXPERIMENTS['transformer'][inp], f'Transformer, {INPUT_LABELS[inp]}', INPUT_COLOURS[inp], '-')
        for inp in INPUTS]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, label, colour, style in series:
        y = [by_horizon[key][f'rmse_{h}min'] for h in HORIZONS]
        ax.plot(HORIZONS, y, style, color=colour, lw=2, marker='o', ms=5,
                markeredgecolor='white', markeredgewidth=1.2, label=label)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel('Minutes after the meal')
    ax.set_ylabel('RMSE (mmol/L)')
    ax.set_ylim(bottom=0)
    ax.set_title('Prediction error by horizon (Transformer)', loc='left', pad=18)
    ax.text(0, 1.01, f'{CV_NOTE}; mean over folds and seeds', transform=ax.transAxes,
            color=TEXT_2, fontsize=9, va='bottom')
    ax.legend(loc='lower right', fontsize=9)
    _save(fig, out, 'cv_rmse_by_horizon_transformer.png')


def fig_mean_rmse_by_input(summary, out):
    """Mean CV RMSE per model type, one bar per input set, +-1 SD across the 3 folds."""
    families = list(EXPERIMENTS)
    width = 0.8 / len(BAR_INPUTS)
    x = np.arange(len(families))
    fig, ax = plt.subplots(figsize=(2.8 * len(families) + 1, 4.8))
    for i, inp in enumerate(BAR_INPUTS):
        for j, fam in enumerate(families):
            xpos = x[j] + (i - (len(BAR_INPUTS) - 1) / 2) * width
            key = EXPERIMENTS[fam][inp]
            if key is None:
                ax.text(xpos, 0.02, 'not run', rotation=90, ha='center', va='bottom',
                        fontsize=8.5, color=TEXT_2)
                continue
            rec = summary[key]
            v, sd = rec['mean_cv_rmse'], rec['sd_across_folds']
            ax.bar(xpos, v, width, color=BAR_COLOURS[inp], edgecolor='white', linewidth=2)
            ax.errorbar(xpos, v, yerr=sd, fmt='none', ecolor=TEXT, elinewidth=1.2, capsize=3)
            ax.text(xpos, v + sd + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=8.5, color=TEXT)
    p = summary['persistence']['mean_cv_rmse']
    ax.axhline(p, color=NEUTRAL, ls='--', lw=1.5)
    ax.text(x[-1] + 0.45, p, f'Persistence {p:.3f}', va='bottom', ha='right', color=TEXT_2, fontsize=9)
    ax.set_ylim(0, p * 1.12)
    ax.set_xticks(x, [FAMILY_LABELS[f] for f in families])
    ax.set_ylabel('Mean RMSE (mmol/L) over horizons')
    ax.set_title('Mean RMSE by model and input', loc='left', fontsize=12, pad=18)
    # Fold SD is shared by all models (some folds are harder), so it overstates the uncertainty of differences
    ax.text(0, 1.01, f'{CV_NOTE}; error bars: SD across the 3 folds (descriptive)',
            transform=ax.transAxes, color=TEXT_2, fontsize=9, va='bottom')
    ax.legend(handles=[Patch(color=BAR_COLOURS[i], label=BAR_LABELS[i]) for i in BAR_INPUTS],
              loc='upper left', ncol=len(BAR_INPUTS), fontsize=9, bbox_to_anchor=(0, 0.97))
    _save(fig, out, 'cv_mean_rmse_by_model.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(REPO_ROOT / 'src' / 'figures_cv'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_transformer_by_horizon(read_table('rmse_by_horizon.csv'), args.out)
    fig_mean_rmse_by_input(read_summary(), args.out)


if __name__ == '__main__':
    main()
