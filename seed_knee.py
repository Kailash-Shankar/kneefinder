"""Knee-point graphs for the long-format results, resolved by seed.

Each (language, method) file holds one curve per
(error level x initial_seed x error_seed) run. Two figures are written per file:

  *_seed_curves.png  learning curves, one panel per error level, every run drawn
                     (colour = initial seed, line style = error seed)
  *_seed_knees.png   where the knee lands for each of those runs

plus one tidy CSV of every knee point.
"""

import numpy as np
import pandas as pd
from kneefinder import KneeFinder
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from pathlib import Path

MODEL = 'crf'
TYPES = ['random', 'al']
LONG_CSV_SUFFIX = '_long.csv'

X_AXIS_MAX = 5000
Y_PAD = 4          # F1 headroom above/below the observed range in the curve panels
RUG_HEIGHT = 0.045  # knee rug height, as a fraction of the panel

METHOD_NAMES = {'random': 'Random Sampling', 'al': 'Active Learning'}

# Initial seed -> colour, error seed -> line style / marker.
# Colours are the first three slots of a CVD-validated categorical palette
# (blue / orange / violet: worst all-pairs deuteranope dE 13.0, all >= 3:1 on white).
SEED_COLORS = {0: '#2a78d6', 1: '#eb6834', 2: '#4a3aa7'}
SEED_STYLES = {1: '-', 2: '--', 3: ':'}
SEED_MARKERS = {1: 'o', 2: 's', 3: '^'}
MEAN_COLOR = '#0b0b0b'
AXIS_COLOR = '#52514e'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'axes.edgecolor': AXIS_COLOR,
    'axes.linewidth': 0.8,
})


def knee_of(x, y):
    """Knee of one curve, or (nan, nan) when there are too few usable points."""
    mask = ~np.isnan(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(x) < 3:
        return np.nan, np.nan
    try:
        knee_x, knee_y = KneeFinder(x, y).find_knee()
    except (AssertionError, ValueError, IndexError):
        return np.nan, np.nan
    return float(knee_x), float(knee_y)


def collect_knees(df):
    """One row per run, plus one 'mean' row per error level."""
    rows = []
    for (error, i_seed, e_seed), run in df.groupby(['error', 'initial_seed', 'error_seed']):
        run = run.sort_values('size')
        knee_x, knee_y = knee_of(run['size'].values, run['F1'].values)
        rows.append({'error': error, 'initial_seed': i_seed, 'error_seed': e_seed,
                     'knee_size': knee_x, 'knee_f1': knee_y, 'is_mean': False})
    for error, grp in df.groupby('error'):
        mean = grp.groupby('size')['F1'].mean().sort_index()
        knee_x, knee_y = knee_of(mean.index.values, mean.values)
        rows.append({'error': error, 'initial_seed': -1, 'error_seed': -1,
                     'knee_size': knee_x, 'knee_f1': knee_y, 'is_mean': True})
    return pd.DataFrame(rows)


def row_major(handles, ncol):
    """matplotlib fills legends column-first; reorder so they read left to right."""
    return [handles[i] for c in range(ncol) for i in range(c, len(handles), ncol)]


def seed_legend(fig, single_error_seed):
    """One key for both encodings: colour = initial seed, line style = error seed."""
    handles = [Line2D([], [], color=SEED_COLORS[s], lw=2, label=f'initial seed {s}')
               for s in sorted(SEED_COLORS)]
    handles += [Line2D([], [], color=AXIS_COLOR, lw=2, ls=SEED_STYLES[s], label=f'error seed {s}')
                for s in sorted(SEED_STYLES)]
    handles += [Line2D([], [], color=MEAN_COLOR, lw=2.4, label='mean of runs'),
                Line2D([], [], color=MEAN_COLOR, marker='*', ls='none', ms=13,
                       label='knee of the mean')]
    note = "error 0% has a single error seed; " if single_error_seed else ''
    ncol = len(handles)
    fig.legend(handles=row_major(handles, ncol), loc='lower center', ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, -0.02),
               title=f"Seeds   ({note}ticks along the bottom of each panel mark that run's own knee)")


def plot_seed_curves(df, knees, lang, method, out_path):
    errors = sorted(df['error'].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)

    # one y-range for every panel, sized to the data rather than to 0-100, so the
    # bend the knee sits on is actually visible
    y_lo = max(0.0, df['F1'].min() - Y_PAD)
    y_hi = min(100.0, df['F1'].max() + Y_PAD)

    for ax, error in zip(axes.ravel(), errors):
        sub = df[df['error'] == error]
        for (i_seed, e_seed), run in sub.groupby(['initial_seed', 'error_seed']):
            run = run.sort_values('size')
            ax.plot(run['size'], run['F1'], color=SEED_COLORS[i_seed],
                    ls=SEED_STYLES[e_seed], lw=1.1, alpha=0.65, zorder=2)

        mean = sub.groupby('size')['F1'].mean().sort_index()
        ax.plot(mean.index, mean.values, color=MEAN_COLOR, lw=2.4, zorder=4)

        # every run's own knee, as a rug pinned to the bottom of the panel
        rug_transform = blended_transform_factory(ax.transData, ax.transAxes)
        run_knees = knees[(knees['error'] == error) & ~knees['is_mean']]
        for _, r in run_knees.dropna(subset=['knee_size']).iterrows():
            ax.plot([r['knee_size']] * 2, [0, RUG_HEIGHT], color=SEED_COLORS[r['initial_seed']],
                    lw=1.4, alpha=0.8, solid_capstyle='butt', transform=rug_transform, zorder=3)

        mean_knee = knees[(knees['error'] == error) & knees['is_mean']].iloc[0]
        if not np.isnan(mean_knee['knee_size']):
            ax.plot(mean_knee['knee_size'], mean_knee['knee_f1'], '*', color=MEAN_COLOR,
                    ms=16, zorder=5)
            ax.annotate(f"knee {mean_knee['knee_size']:.0f}\nF1 {mean_knee['knee_f1']:.1f}",
                        (mean_knee['knee_size'], mean_knee['knee_f1']),
                        textcoords='offset points', xytext=(9, -26), color=MEAN_COLOR,
                        bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='none', alpha=0.75))

        spread = run_knees['knee_size'].dropna()
        extent = f'{spread.min():.0f} to {spread.max():.0f}' if len(spread) else 'n/a'
        ax.set_title(f'Error {error}%    (run knees {extent})')
        ax.grid(True, alpha=0.25, lw=0.6)
        ax.set_xlim(0, min(X_AXIS_MAX, df['size'].max() * 1.05))
        ax.set_ylim(y_lo, y_hi)

    for ax in axes[-1]:
        ax.set_xlabel('Dataset Size')
    for ax in axes[:, 0]:
        ax.set_ylabel('F1 Score')

    fig.suptitle(f'{METHOD_NAMES[method]} in {lang.capitalize()} ({MODEL}): '
                 f'every seed run, with knee points', y=0.985)
    seed_legend(fig, single_error_seed=0 in errors)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_knee_spread(knees, lang, method, out_path):
    errors = sorted(knees['error'].unique())
    runs = knees[~knees['is_mean']].dropna(subset=['knee_size'])
    means = knees[knees['is_mean']].dropna(subset=['knee_size']).sort_values('error')

    fig, ax = plt.subplots(figsize=(11, 7))

    # every run gets its own x slot inside the error group: initial seed sets the
    # block, error seed the position within it, so no two markers land on top of
    # each other and you can count the runs
    i_seeds, e_seeds = sorted(SEED_COLORS), sorted(SEED_MARKERS)
    block, step = 2.8, 0.85
    for _, r in runs.iterrows():
        dodge = (i_seeds.index(r['initial_seed']) - 1) * block \
            + (e_seeds.index(r['error_seed']) - 1) * step
        ax.plot(r['error'] + dodge, r['knee_size'], marker=SEED_MARKERS[r['error_seed']],
                color=SEED_COLORS[r['initial_seed']], ls='none', ms=9,
                markeredgecolor='white', markeredgewidth=0.8, zorder=3)

    for error in errors:  # a faint rule under each error group
        ax.axvline(error, color=AXIS_COLOR, lw=0.6, alpha=0.2, zorder=1)

    ax.plot(means['error'], means['knee_size'], color=MEAN_COLOR, lw=1.6,
            marker='*', ms=17, zorder=4)
    for _, r in means.iterrows():
        ax.annotate(f"{r['knee_size']:.0f}", (r['error'], r['knee_size']),
                    textcoords='offset points', xytext=(0, 15), ha='center', color=MEAN_COLOR)

    handles = [Line2D([], [], color=SEED_COLORS[s], marker='o', ls='none', ms=9,
                      label=f'initial seed {s}') for s in i_seeds]
    handles += [Line2D([], [], color=AXIS_COLOR, marker=SEED_MARKERS[s], ls='none', ms=9,
                       label=f'error seed {s}') for s in e_seeds]
    handles += [Line2D([], [], color=MEAN_COLOR, marker='*', ms=15,
                       label='knee of the mean curve')]
    ax.legend(handles=row_major(handles, 4), frameon=False, loc='upper left', ncol=4,
              columnspacing=1.2)

    ax.set_xticks(errors)
    ax.set_xticklabels([f'{e}%' for e in errors])
    ax.set_xlabel('Annotation Error Level')
    ax.set_ylabel('Knee Point (Dataset Size)')
    ax.set_title(f'{METHOD_NAMES[method]} in {lang.capitalize()} ({MODEL}): '
                 f'knee point of each seed run')
    ax.grid(True, axis='y', alpha=0.25, lw=0.6)
    ax.set_ylim(0, knees['knee_size'].max() * 1.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


out_dir = Path(f'./knee_points/{MODEL}/seeds')
out_dir.mkdir(parents=True, exist_ok=True)

for method in TYPES:
    all_knees = []
    for csv_file in sorted(Path(f'./data/segmentation_{MODEL}').glob(f'*_{method}{LONG_CSV_SUFFIX}')):
        lang = csv_file.name.removesuffix(f'_{method}{LONG_CSV_SUFFIX}')
        df = pd.read_csv(csv_file)

        knees = collect_knees(df)
        plot_seed_curves(df, knees, lang, method, out_dir / f'{lang}_{method}_seed_curves.png')
        plot_knee_spread(knees, lang, method, out_dir / f'{lang}_{method}_seed_knees.png')

        knees.insert(0, 'lang', lang)
        knees.insert(1, 'method', method)
        all_knees.append(knees)

        run_knees = knees[~knees['is_mean']]['knee_size'].dropna()
        mean_knees = knees[knees['is_mean']]['knee_size'].dropna()
        print(f'{lang:16s} {method:6s} mean-curve knees {mean_knees.min():.0f}-{mean_knees.max():.0f}'
              f' | per-run knees {run_knees.min():.0f}-{run_knees.max():.0f}'
              f' (median {run_knees.median():.0f})')

    table = pd.concat(all_knees, ignore_index=True)
    out_csv = out_dir / f'knee_points_{method}.csv'
    table.to_csv(out_csv, index=False)
    print(f'-> {len(table)} knee points written to {out_csv}\n')
