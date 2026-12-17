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


# Paired differences (variant minus reference, mmol/L) with 95% paired participant-bootstrap CI
# (2000 resamples), combined Transformer. Hard-coded from the saved bootstrap table of
# model_data_comparison.ipynb (cell 16, `bootstrap_comparisons`), rounded to 4 decimals.
# "base" = combined Transformer with the default settings; ensembles average seeds 42-44.
TRANSFORMER_REFINEMENTS = [
    # (variant, reference, difference, CI low, CI high)
    ('Optuna hyperparameters',  'base, 3-seed ens.', -0.0011, -0.0023, +0.0002),
    ('MLP readout head',        'base, 3-seed ens.', +0.0006, -0.0005, +0.0018),
    ('Recent-glucose features', 'base, 3-seed ens.', -0.0003, -0.0017, +0.0013),
    ('3-seed ensemble',         'base, seed 42 only', -0.0055, -0.0070, -0.0041),
]


def fig_transformer_refinements(out, limit=0.008):
    """Forest plot of paired RMSE differences, sized for one IEEE column (no title: caption in LaTeX)."""
    # Exact figure size ('standard' bbox, not the style's 'tight'), small fonts for a 3.5 in column
    small = {'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 7,
             'savefig.bbox': 'standard'}
    with plt.rc_context(small):
        fig, ax = plt.subplots(figsize=(3.5, 1.8), layout='constrained')
        ax.axvspan(-limit, 0, color=INPUT_COLOURS['combined'], alpha=0.07, lw=0)
        ax.axvline(0, color=TEXT_2, ls='--', lw=0.9)
        for y, (_, _, diff, lo, hi) in enumerate(TRANSFORMER_REFINEMENTS):
            colour = INPUT_COLOURS['combined'] if (lo > 0 or hi < 0) else NEUTRAL   # CI excludes 0
            ax.plot([lo, hi], [y, y], color=colour, lw=1.6, solid_capstyle='round')
            ax.plot(diff, y, 'o', color=colour, ms=4.5, markeredgecolor='white', markeredgewidth=0.8)
        # Two-line labels: what changed, then what it is paired with
        labels = [f'{variant}\nvs {reference}' for variant, reference, *_ in TRANSFORMER_REFINEMENTS]
        ax.set_yticks(range(len(TRANSFORMER_REFINEMENTS)), labels, linespacing=1.0)
        ax.set_ylim(len(TRANSFORMER_REFINEMENTS) - 0.5, -0.5)   # first row on top
        ax.set_xlim(-limit, limit)
        ax.set_xticks(np.arange(-limit, limit + 1e-9, 0.004))
        ax.xaxis.set_major_formatter(lambda v, _: f'{v:+.3f}' if abs(v) > 1e-12 else '0')
        ax.set_xlabel('Change in mean RMSE (variant - reference, mmol/L)\n'
                      'Negative values favor the variant')
        ax.text(0, 1.04, 'Paired 95% participant-bootstrap CI',
                transform=ax.transAxes, ha='left', va='bottom', fontsize=6.5, color=TEXT_2)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
        for ext in ('png', 'pdf'):
            path = os.path.join(out, f'cv_transformer_refinements.{ext}')
            fig.savefig(path, dpi=300)
            print('wrote', path)
        plt.close(fig)


# Positive iAUC: predicted directly vs derived from the predicted curve (combined inputs).
IAUC_METHODS = {   # method -> (legend label, colour)
    'direct_raw':  ('Direct, raw target',   '#b39ddb'),
    'direct_log':  ('Direct, log1p target', '#7e57c2'),
    'curve':       ('From predicted curve', INPUT_COLOURS['combined']),
}
# PLACEHOLDER VALUES, NOT RESULTS: only to preview the layout until the CV iAUC run exists.
# (model, method, MAE pooled, 95% CI low, 95% CI high), mmol*h/L
MOCK_IAUC = [
    ('Ridge',       'direct_raw', 0.68, 0.665, 0.695),
    ('Ridge',       'direct_log', 0.64, 0.625, 0.655),
    ('Ridge',       'curve',      0.62, 0.605, 0.635),
    ('Boosting',    'direct_raw', 0.63, 0.615, 0.645),
    ('Boosting',    'direct_log', 0.60, 0.585, 0.615),
    ('Boosting',    'curve',      0.59, 0.575, 0.605),
    ('Transformer', 'direct_log', 0.59, 0.575, 0.605),
    ('Transformer', 'curve',      0.60, 0.585, 0.615),
]
# Predicting iAUC = 0 (flat persistence curve) gives MAE = mean observed iAUC:
# 1.1156 mmol*h/L over the 49,417 Cohort B train meals (notebook cell 11).
IAUC_ZERO_MAE = 1.1156


def fig_iauc_direct_vs_curve(rows, out, mock=False, zero_mae=IAUC_ZERO_MAE):
    """Positive-iAUC MAE per model: direct prediction(s) next to the curve-derived value, 95% CI.
    rows: (model, method in IAUC_METHODS, MAE, CI low, CI high); zero_mae: MAE of predicting 0.
    Also called from model_data_comparison.ipynb (last section) with the real CV values.
    One IEEE column, no title (caption in LaTeX). mock=True watermarks it and adds _MOCK to the name."""
    small = {'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 6.5,
             'savefig.bbox': 'standard'}
    models = list(dict.fromkeys(r[0] for r in rows))           # keep first-seen order
    width = 0.8 / len(IAUC_METHODS)
    with plt.rc_context(small):
        fig, ax = plt.subplots(figsize=(3.5, 2.2), layout='constrained')
        for j, model in enumerate(models):
            group = [r for r in rows if r[0] == model]
            for i, (_, method, v, lo, hi) in enumerate(group):   # centre the bars of each group
                xpos = j + (i - (len(group) - 1) / 2) * width
                ax.bar(xpos, v, width, color=IAUC_METHODS[method][1], edgecolor='white', linewidth=1)
                ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], fmt='none', ecolor=TEXT,
                            elinewidth=0.9, capsize=2)
        ax.axhline(zero_mae, color=NEUTRAL, ls='--', lw=1)
        ax.text(len(models) - 0.55, zero_mae, f'Predict iAUC = 0: {zero_mae:.3f}',
                ha='right', va='bottom', color=TEXT_2, fontsize=6)
        ax.set_ylim(0, zero_mae * 1.12)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_xticks(range(len(models)), models)
        ax.set_ylabel('Positive iAUC MAE (mmol·h/L)')
        ax.grid(axis='x', visible=False)
        used = [m for m in IAUC_METHODS if any(r[1] == m for r in rows)]
        # Legend above the axes, so it never covers bars or the reference line
        ax.legend(handles=[Patch(color=IAUC_METHODS[m][1], label=IAUC_METHODS[m][0]) for m in used],
                  loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(used), fontsize=6,
                  handlelength=1.2, columnspacing=0.9, borderaxespad=0.2)
        name = 'cv_iauc_direct_vs_curve'
        if mock:
            ax.text(0.5, 0.45, 'MOCK DATA', transform=ax.transAxes, ha='center', va='center',
                    fontsize=26, color='#d62728', alpha=0.25, rotation=20, fontweight='bold')
            name += '_MOCK'
        for ext in (('png',) if mock else ('png', 'pdf')):
            path = os.path.join(out, f'{name}.{ext}')
            fig.savefig(path, dpi=300)
            print('wrote', path)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(REPO_ROOT / 'src' / 'figures_cv'))
    ap.add_argument('--mock-iauc', action='store_true',
                    help='also draw the iAUC figure with placeholder values (layout preview only)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_transformer_by_horizon(read_table('rmse_by_horizon.csv'), args.out)
    fig_mean_rmse_by_input(read_summary(), args.out)
    fig_transformer_refinements(args.out)
    if args.mock_iauc:
        fig_iauc_direct_vs_curve(MOCK_IAUC, args.out, mock=True)


if __name__ == '__main__':
    main()
