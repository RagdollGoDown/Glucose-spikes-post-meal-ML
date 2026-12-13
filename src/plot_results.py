"""
Figures for the presentation, built from one or more main.py logs.

Usage:
    python plot_results.py results_2026-11-30.log results_combined.log --out figures
    python plot_results.py results_2026-11-30.log results_combined.log --out figures --metric mae
    python plot_results.py results_2026-11-30.log results_combined.log --out figures --metric mse

When several logs contain the same model, the LAST log given wins.
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HORIZONS = [15, 30, 45, 60, 75, 90, 105, 120]

# Colours follow the INPUT SET in every figure (fixed order, never by rank)
INPUT_COLOURS = {'cgm': '#257de0', 'food': '#f47230', 'combined': '#00b894', 'combined_meta': '#7e57c2'}
INPUT_LABELS = {'cgm': 'CGM only', 'food': 'Food only', 'combined': 'CGM + food',
                'combined_meta': 'CGM + food + metadata'}
INPUTS = ['cgm', 'food', 'combined', 'combined_meta']
NEUTRAL = '#9c9c9c'          # baselines (persistence, train loss)
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_2, 'xtick.color': TEXT_2,
    'ytick.color': TEXT_2, 'text.color': TEXT, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
})

NUM = r'([-+]?\d+\.\d+)'


# ====================================================================== parsing

def parse_logs(paths):
    """Return {model: {...}}, {(a, b): RMSE (diff, lo, hi)} and {(a, b): MSE (diff, lo, hi)}."""
    models, pairs, pairs_mse = {}, {}, {}
    for path in paths:
        current, in_pairs = None, False
        with open(path) as f:
            for line in f:
                line = line.rstrip('\n')
                m = re.match(r'^-{20,}(.+)$', line)
                if m:
                    current = m.group(1).strip()
                    in_pairs = current == 'paired comparisons'
                    if not in_pairs:
                        models[current] = {'epochs': []}   # a later log replaces the model
                    continue
                if in_pairs:
                    m = re.match(rf'^(\S+) - (\S+): mean (RMSE|MSE) difference {NUM} \S+ \[{NUM}, {NUM}\]', line)
                    if m:
                        target = pairs if m.group(3) == 'RMSE' else pairs_mse
                        target[(m.group(1), m.group(2))] = tuple(float(m.group(i)) for i in (4, 5, 6))
                    continue
                if current is None:
                    continue
                rec = models[current]
                if line.strip().startswith('RMSE per horizon'):
                    rec['rmse_h'] = [float(x) for x in line.split(':', 1)[1].split(',')]
                if line.strip().startswith('MAE  per horizon'):
                    rec['mae_h'] = [float(x) for x in line.split(':', 1)[1].split(',')]
                m = re.search(rf'mean MAE\s+pooled {NUM} \[{NUM}, {NUM}\]', line)
                if m:
                    rec['mae'] = tuple(float(m.group(i)) for i in (1, 2, 3))
                m = re.search(rf'mean RMSE\s+pooled {NUM} \[{NUM}, {NUM}\]', line)
                if m:
                    rec['rmse'] = tuple(float(m.group(i)) for i in (1, 2, 3))
                m = re.search(rf'mean MSE\s+pooled {NUM} \[{NUM}, {NUM}\]', line)
                if m:
                    rec['mse'] = tuple(float(m.group(i)) for i in (1, 2, 3))
                m = re.search(rf'^\s+MAE\s+pooled {NUM} \[{NUM}, {NUM}\]', line)
                if m:   # iAUC MAE (curve MAE lines start with "mean MAE")
                    kind = 'iauc_direct' if rec.get('iauc_kind') == 'direct' else 'iauc_curve'
                    rec[kind] = tuple(float(m.group(i)) for i in (1, 2, 3))
                if 'positive iAUC' in line:
                    rec['iauc_kind'] = 'direct' if '(direct)' in line else 'curve'
                m = re.match(rf'^epoch (\d+): train MSE {NUM}, tune MSE {NUM}', line)
                if m:
                    rec['epochs'].append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
                m = re.match(r'^restored best epoch (\d+)', line)
                if m:
                    rec['best_epoch'] = int(m.group(1))
    return models, pairs, pairs_mse


def _per_horizon(rec, metric):
    """Per-horizon error: RMSE as logged, or MSE = RMSE^2 (exact, horizon by horizon)."""
    if metric == 'mae':
        return np.array(rec['mae_h'])
    y = np.array(rec['rmse_h'])
    return y ** 2 if metric == 'mse' else y


def _mean_with_ci(rec, metric):
    """(value, lo, hi). For MSE without logged intervals: exact mean of RMSE^2, no interval (lo = hi = None)."""
    if metric in ('rmse', 'mae'):
        return rec[metric]
    if 'mse' in rec:
        return rec['mse']
    v = float(np.mean(np.array(rec['rmse_h']) ** 2))
    return v, None, None


UNITS = {'rmse': 'RMSE (mmol/L)', 'mse': 'MSE ((mmol/L)²)', 'mae': 'MAE (mmol/L)'}


def _save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


# ====================================================================== figures

FAMILY_LABELS = {'ridge': 'Ridge', 'boost': 'Boosting', 'mlp': 'MLP', 'transformer': 'Transformer'}


def fig_by_horizon(models, out, metric='rmse', family='transformer'):
    """Error per horizon for one model type (e.g. MLP): CGM only, food only, CGM + food, vs persistence."""
    series = [('persistence', 'Persistence (no change)', NEUTRAL, '--')] + [
        (f'{inp}_{family}', INPUT_LABELS[inp], INPUT_COLOURS[inp], '-') for inp in INPUTS]
    if not any(key in models for key, *_ in series[1:]):
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, label, colour, style in series:
        if key not in models or 'rmse_h' not in models[key]:
            continue
        y = _per_horizon(models[key], metric)
        ax.plot(HORIZONS, y, style, color=colour, lw=2, marker='o', ms=5,
                markeredgecolor='white', markeredgewidth=1.2, label=label)
        ax.annotate(label, (HORIZONS[-1], y[-1]), xytext=(8, 0), textcoords='offset points',
                    va='center', color=TEXT, fontsize=10)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel('Minutes after the meal')
    ax.set_ylabel(UNITS[metric])
    ax.set_ylim(bottom=0)
    ax.set_xlim(10, 150)
    ax.set_title(f'Prediction error ({metric.upper()}) by horizon ({FAMILY_LABELS[family]}, validation)', loc='left')
    ax.legend(loc='lower right', fontsize=9)
    _save(fig, out, f'1_{metric}_by_horizon_{family}.png')


def fig_combined_by_family(models, out, metric='rmse'):
    """CGM + food models by horizon: every model type on the same inputs.
    Lines are close together, so identity is carried by line style + marker + legend, not by end labels."""
    styles = {'ridge': (TEXT_2, ':', 's'), 'boost': (TEXT, '--', '^'),
              'mlp': ('#0b7a5e', '-.', 'D'), 'transformer': (INPUT_COLOURS['combined'], '-', 'o')}
    keys = [f for f in FAMILY_LABELS if f'combined_{f}' in models]
    if len(keys) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for f in keys:
        colour, style, marker = styles[f]
        ax.plot(HORIZONS, _per_horizon(models[f'combined_{f}'], metric), style, color=colour, lw=2,
                marker=marker, ms=5, markeredgecolor='white', markeredgewidth=1.0,
                label=f'{FAMILY_LABELS[f]} (CGM + food)')
    ax.set_xticks(HORIZONS)
    ax.set_xlabel('Minutes after the meal')
    ax.set_ylabel(UNITS[metric])
    # Zoomed axis (not from 0): the models differ by a few hundredths, which a 0-based axis hides
    ax.set_title(f'CGM + food models by horizon ({metric.upper()}, validation, zoomed axis)', loc='left')
    ax.legend(loc='lower right', fontsize=9)
    _save(fig, out, f'1_{metric}_by_horizon_combined_models.png')


def fig_mean_rmse(models, out, metric='rmse'):
    """Mean error with 95% participant-bootstrap CI: model family x input set."""
    families = [('ridge', 'Ridge'), ('boost', 'Boosting'), ('mlp', 'MLP'), ('transformer', 'Transformer')]
    # Only show the input sets and model types present in the logs
    inputs = [i for i in INPUTS if any(f'{i}_{f}' in models for f, _ in families)]
    families = [(f, lab) for f, lab in families if any(f'{i}_{f}' in models for i in inputs)]
    width = 0.8 / len(inputs)
    fig, ax = plt.subplots(figsize=(2.4 * len(families) + 1, 4.6))
    x = np.arange(len(families))
    any_missing_ci = False
    for i, inp in enumerate(inputs):
        for j, (fam, _) in enumerate(families):
            key = f'{inp}_{fam}'
            if key not in models or 'rmse' not in models[key]:
                continue
            v, lo, hi = _mean_with_ci(models[key], metric)
            xpos = x[j] + (i - (len(inputs) - 1) / 2) * width
            ax.bar(xpos, v, width, color=INPUT_COLOURS[inp], edgecolor='white', linewidth=2)
            if lo is None:
                any_missing_ci, top = True, v
            else:
                ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], fmt='none', ecolor=TEXT, elinewidth=1.2, capsize=3)
                top = hi
            ax.text(xpos, top + 0.015, f'{v:.3f}', ha='center', va='bottom',
                    fontsize=8.5 if len(inputs) <= 3 else 7.5, color=TEXT)
    if 'persistence' in models:
        p = _mean_with_ci(models['persistence'], metric)[0]
        ax.axhline(p, color=NEUTRAL, ls='--', lw=1.5)
        ax.text(x[-1] + 0.45, p, f'Persistence {p:.3f}', va='bottom', ha='right', color=TEXT_2, fontsize=9)
        ax.set_ylim(0, p * 1.12)
    ax.set_xticks(x, [f for _, f in families])
    ax.set_ylabel(f'Mean {UNITS[metric]} over horizons')
    ci_note = '95% CI over participants' if not any_missing_ci else 'intervals need a rerun with MSE logging'
    ax.set_title(f'Mean {metric.upper()} by model and input ({ci_note})', loc='left', fontsize=12)
    ax.legend(handles=[Patch(color=INPUT_COLOURS[i], label=INPUT_LABELS[i]) for i in inputs],
              loc='upper left', ncol=len(inputs), fontsize=9)
    _save(fig, out, f'2_mean_{metric}_by_model.png')


def fig_paired(pairs, out, metric='rmse'):
    """Forest plot of paired differences (a - b) with 95% CI."""
    order = [('combined_meta_transformer', 'combined_transformer'),
             ('combined_meta_boost', 'combined_boost'),
             ('combined_meta_mlp', 'combined_mlp'),
             ('combined_meta_ridge', 'combined_ridge'),
             ('combined_meta_transformer', 'combined_meta_boost'),
             ('combined_transformer', 'combined_boost'),
             ('combined_transformer', 'cgm_transformer'),
             ('combined_transformer', 'food_transformer'),
             ('combined_transformer', 'combined_mlp'),
             ('combined_mlp', 'combined_boost'),
             ('cgm_transformer', 'cgm_mlp'),
             ('food_transformer', 'food_mlp'),
             ('combined_boost', 'cgm_boost'),
             ('combined_boost', 'food_boost'),
             ('cgm_transformer', 'cgm_boost'),
             ('food_transformer', 'food_boost'),
             ('cgm_transformer', 'food_transformer'),
             ('food_boost', 'food_mean')]
    rows = [(a, b, *pairs[(a, b)]) for a, b in order if (a, b) in pairs]
    if not rows:
        print(f'paired comparisons ({metric.upper()}): none in the logs, rerun main.py with the updated evaluate.py')
        return
    pretty = lambda s: (s.replace('combined_meta', 'combined+meta').replace('_', ' ')
                        .replace('cgm', 'CGM').replace('boost', 'boosting').replace('mlp', 'MLP'))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.4))
    for i, (a, b, d, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        clear = hi < 0 or lo > 0
        colour = TEXT if clear else NEUTRAL
        ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle='round')
        ax.plot(d, y, 'o', color=colour, ms=7, markeredgecolor='white', markeredgewidth=1.5)
        ax.text(max(hi, 0) + 0.006, y, f'{d:+.3f}', va='center', fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_yticks(range(len(rows)), [f'{pretty(a)}  vs  {pretty(b)}' for a, b, *_ in rows][::-1], fontsize=9)
    ax.set_xlabel(f'Difference in mean {UNITS[metric]}, first minus second  ←  first model better')
    ax.set_title('Paired comparisons on the same meals (95% CI over participants)', loc='left')
    ax.grid(axis='y', visible=False)
    lo_all = min(r[3] for r in rows)
    ax.set_xlim(lo_all - 0.02, max(0.09, max(r[4] for r in rows) + 0.06))
    ax.legend(handles=[Line2D([], [], color=TEXT, marker='o', lw=2, label='CI excludes 0'),
                       Line2D([], [], color=NEUTRAL, marker='o', lw=2, label='CI includes 0')],
              loc='lower right', fontsize=9)
    _save(fig, out, f'3_paired_comparisons_{metric}.png')


def fig_iauc(models, out):
    """Positive iAUC MAE: curve-derived (from boosting curves) vs direct (boosting), per input set."""
    inputs = ['cgm', 'food', 'combined']
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(inputs))
    for i, inp in enumerate(inputs):
        for k, (key, field, hatch, offset) in enumerate([
                (f'{inp}_boost', 'iauc_curve', None, -0.5),
                (f'{inp}_iauc_boost', 'iauc_direct', '///', 0.5)]):
            if key not in models or field not in models[key]:
                continue
            v, lo, hi = models[key][field]
            xpos = x[i] + offset * (width + 0.02)
            ax.bar(xpos, v, width, color=INPUT_COLOURS[inp] if hatch is None else 'white',
                   edgecolor=INPUT_COLOURS[inp], hatch=hatch, linewidth=2)
            ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], fmt='none', ecolor=TEXT, elinewidth=1.2, capsize=3)
            ax.text(xpos, hi + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=9, color=TEXT)
    ct = models.get('combined_transformer', {}).get('iauc_curve')
    if ct:
        ax.axhline(ct[0], color=INPUT_COLOURS['combined'], ls=':', lw=1.5)

    if 'iauc_mean' in models and 'iauc_direct' in models['iauc_mean']:
        m = models['iauc_mean']['iauc_direct'][0]
        ax.axhline(m, color=NEUTRAL, ls='--', lw=1.5)
        ax.text(x[-1] + 0.45, m, f'Predict the mean {m:.3f}', va='bottom', ha='right', color=TEXT_2, fontsize=9)
    ax.set_xticks(x, [INPUT_LABELS[i] for i in inputs])
    ax.set_xlim(-0.6, x[-1] + 0.65)
    ax.set_ylabel('Positive iAUC MAE (mmol·h/L)')
    ax.set_ylim(0, 1.1)
    ax.set_title('Positive iAUC error: from the predicted curve vs predicted directly (boosting)', loc='left',
                 fontsize=12)
    handles = [Patch(facecolor=TEXT_2, label='Curve-derived'),
               Patch(facecolor='white', edgecolor=TEXT_2, hatch='///', label='Direct')]
    if ct:
        handles.append(Line2D([], [], color=INPUT_COLOURS['combined'], ls=':', lw=1.5,
                              label=f'CGM + food Transformer, curve-derived ({ct[0]:.3f})'))
    ax.legend(handles=handles, loc='upper left', ncol=3, fontsize=8.5)
    _save(fig, out, '4_iauc_curve_vs_direct.png')


def fig_training(models, out):
    """Train vs tuning loss per epoch for each Transformer (small multiples)."""
    keys = [k for k in ['cgm_transformer', 'food_transformer', 'combined_transformer']
            if models.get(k, {}).get('epochs')]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        inp = key.split('_')[0]
        ep = np.array(models[key]['epochs'])
        ax.plot(ep[:, 0], ep[:, 1], color=NEUTRAL, lw=2, label='Train')
        ax.plot(ep[:, 0], ep[:, 2], color=INPUT_COLOURS[inp], lw=2, label='Tuning (held-out participants)')
        best = models[key].get('best_epoch')
        if best is not None:
            ax.axvline(best, color=TEXT_2, lw=1, ls=':')
            ax.text(best, 0.98, f'best epoch {best} ', transform=ax.get_xaxis_transform(),
                    fontsize=8.5, color=TEXT_2, va='top', ha='right')
        ax.set_title(INPUT_LABELS[inp], loc='left', fontsize=11)
        ax.set_xlabel('Epoch')
    axes[0].set_ylabel('MSE (normalised target)')
    handles = [Line2D([], [], color=NEUTRAL, lw=2, label='Train'),
               Line2D([], [], color=TEXT_2, lw=2, label='Tuning set (held-out training participants, colour = input)')]
    fig.suptitle('Transformer training with early stopping', x=0.01, ha='left', fontweight='bold', fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=9)
    _save(fig, out, '5_training_curves.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', default='figures')
    ap.add_argument('--metric', choices=['rmse', 'mae', 'mse'], default='rmse')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    models, pairs, pairs_mse = parse_logs(args.logs)
    for family in FAMILY_LABELS:
        fig_by_horizon(models, args.out, args.metric, family)
    fig_combined_by_family(models, args.out, args.metric)
    fig_mean_rmse(models, args.out, args.metric)
    if args.metric == 'mae':
        print('paired comparisons are computed in RMSE (and MSE), not MAE: skipped')
    else:
        fig_paired(pairs if args.metric == 'rmse' else pairs_mse, args.out, args.metric)
    fig_iauc(models, args.out)
    fig_training(models, args.out)


if __name__ == '__main__':
    main()