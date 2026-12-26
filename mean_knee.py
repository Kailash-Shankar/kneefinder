"""Seed-averaged knee-point graphs for the long-format results.

Usage: python mean_knee.py [dataset ...]
  dataset = segmentation_crf | segmentation_transformer | inflection_transformer
            (or the short names crf | transformer | inflection); default: all three

For each (language, method) file:
  * average every (initial_seed x error_seed) run into one curve per error level
  * plot the six error-level curves together with their knee points
    (same colours, markers, axes and legend as remake_knee.py)
  * record the standard deviation across seeds alongside the means

Segmentation is scored by F1, inflection by accuracy; the knee is found on that score.

Tables written to knee_points/{dataset}/mean/:
  {dataset}_curve_stats_{method}.csv  one row per lang x error x dataset size:
                                      n_runs, mean and std of every metric in the file
  {dataset}_knee_stats_{method}.csv   one row per lang x error: knee of the averaged
                                      curve, plus mean / std / min / max of the per-run knees

Standard deviations are sample std (ddof=1) across runs. Error 0% has a single
error seed, so it has fewer runs than the other levels (crf: 3 vs 9;
transformer: 2 vs 4); n_runs in both tables records the count.
"""

import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd
from kneefinder import KneeFinder
import matplotlib.pyplot as plt
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    key: str          # used in folder and file names, e.g. segmentation_crf
    task: str         # Segmentation / Inflection
    model: str        # CRF / Transformer
    data_dir: str     # folder holding the {lang}_{method}_long.csv files
    metric: str       # score the curves and knees are drawn from
    metrics: tuple    # every score column in the files (all get mean/std)

    @property
    def label(self):
        return f'{self.task} ({self.model})'

    @property
    def m(self):
        """metric for column names: knee_f1, knee_accuracy, ..."""
        return self.metric.lower()

    def out_dir(self, kind):
        path = Path('./knee_points') / self.key / kind
        path.mkdir(parents=True, exist_ok=True)
        return path

    def files(self, method):
        """(lang, csv path) for every language with results for this method."""
        for csv_file in sorted(Path(self.data_dir).glob(f'*_{method}{LONG_CSV_SUFFIX}')):
            yield csv_file.name.removesuffix(f'_{method}{LONG_CSV_SUFFIX}'), csv_file


LONG_CSV_SUFFIX = '_long.csv'
DATASETS = {d.key: d for d in [
    Dataset('segmentation_crf', 'Segmentation', 'CRF', 'data/segmentation_crf',
            'F1', ('Precision', 'Recall', 'F1')),
    Dataset('segmentation_transformer', 'Segmentation', 'Transformer', 'data/segmentation_transformer',
            'F1', ('Precision', 'Recall', 'F1')),
    Dataset('inflection_transformer', 'Inflection', 'Transformer', 'data/inflection_transformer',
            'Accuracy', ('Accuracy', 'EditDistance')),
]}
ALIASES = {'crf': 'segmentation_crf', 'transformer': 'segmentation_transformer',
           'inflection': 'inflection_transformer'}

TYPES = ['random', 'al']
RUN_KEYS = ['initial_seed', 'error_seed']

X_AXIS_MAX = 5000
Y_AXIS_MAX = 100
X_TICK_INTERVAL = 500
Y_TICK_INTERVAL = 10

METHOD_NAMES = {'random': 'Random Sampling', 'al': 'Active Learning'}
METHOD_SLUGS = {'random': 'random_sampling', 'al': 'active_learning'}
METRIC_TITLES = {'F1': 'F1 Scores', 'Accuracy': 'Accuracy'}
METRIC_AXIS = {'F1': 'Mean F1 Score', 'Accuracy': 'Mean Accuracy'}
COLORS = {0: 'b', 10: 'y', 20: 'g', 30: 'r', 40: 'm', 50: 'c'}
MARKERS = {0: 'o', 10: 's', 20: '^', 30: 'd', 40: 'v', 50: 'h'}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 26,
    'axes.titlesize': 32,
    'axes.titleweight': 'bold',
    'axes.labelsize': 30,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
    'legend.fontsize': 23,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
})


def selected_datasets(argv=None):
    """Datasets named on the command line (short names allowed); all of them by default."""
    names = (sys.argv if argv is None else argv)[1:]
    return [DATASETS[ALIASES.get(n, n)] for n in names] or list(DATASETS.values())


def knee_of(x, y):
    knee_x, knee_y = KneeFinder(np.asarray(x), np.asarray(y)).find_knee()
    return float(knee_x), float(knee_y)


def curve_stats(df, metrics):
    """Mean and std across seed runs at every (error, size)."""
    grouped = df.groupby(['error', 'size'])
    stats = grouped[list(metrics)].agg(['mean', 'std'])
    stats.columns = [f'{metric}_{stat}' for metric, stat in stats.columns]
    stats.insert(0, 'n_runs', grouped.size())
    return stats.reset_index()


def knee_stats(ds, df, curves):
    """Knee of the averaged curve, and the spread of the individual runs' knees."""
    rows = []
    for error, grp in df.groupby('error'):
        mean_curve = curves[curves['error'] == error].sort_values('size')
        knee_x, knee_y = knee_of(mean_curve['size'], mean_curve[f'{ds.metric}_mean'])

        run_knees = np.array([knee_of(run.sort_values('size')['size'],
                                      run.sort_values('size')[ds.metric])
                              for _, run in grp.groupby(RUN_KEYS)])
        rows.append({
            'error': error,
            'n_runs': len(run_knees),
            'knee_size': knee_x,
            f'knee_{ds.m}': knee_y,
            'run_knee_size_mean': run_knees[:, 0].mean(),
            'run_knee_size_std': run_knees[:, 0].std(ddof=1),
            'run_knee_size_min': run_knees[:, 0].min(),
            'run_knee_size_max': run_knees[:, 0].max(),
            f'run_knee_{ds.m}_mean': run_knees[:, 1].mean(),
            f'run_knee_{ds.m}_std': run_knees[:, 1].std(ddof=1),
        })
    return pd.DataFrame(rows)


def fitted_axes(ds, curves, y_pad=1, y_round=5, x_tick=200, y_tick=5):
    """plot() keyword arguments that fit both axes to the data ("walkthrough" view).

    y runs from just below the lowest mean score to just above the highest, rounded
    out to the nearest y_round; x from 0 to just past the largest dataset size.
    The two-column legend goes in the lower right, which a rising curve leaves empty.
    """
    col = curves[f'{ds.metric}_mean']
    y_lo = max(0, np.floor((col.min() - y_pad) / y_round) * y_round)
    y_hi = min(100, np.ceil((col.max() + y_pad) / y_round) * y_round)
    x_tick = x_tick if curves['size'].max() <= 2000 else 2 * x_tick
    return dict(xlim=(0, curves['size'].max() + 50), ylim=(y_lo, y_hi),
                x_tick=x_tick, y_tick=y_tick, legend_cols=2, legend_loc='lower right')


def display_name(lang):
    """'halh_mongolian' -> 'Halh Mongolian', 'shipibo-konibo' -> 'Shipibo-Konibo'."""
    return lang.replace('_', ' ').title()


def file_name(ds, subject, method, kind):
    """segmentation_crf_finnish_active_learning_knee_points.png, etc."""
    return f'{ds.key}_{subject}_{METHOD_SLUGS[method]}_{kind}.png'


def plot(ds, curves, knees, method, where, out_path,
         xlim=(0, X_AXIS_MAX), ylim=(0, Y_AXIS_MAX),
         x_tick=X_TICK_INTERVAL, y_tick=Y_TICK_INTERVAL, legend_cols=1, legend_loc='best'):
    """where: 'in Finnish', 'across All Languages', ... (end of the title's second line).
    knees=None draws the curves alone, with no knee stars and no knee wording in the title."""
    plt.figure(figsize=(16, 11))
    for error in sorted(curves['error'].unique()):
        error = int(error)
        curve = curves[curves['error'] == error].sort_values('size')
        c, m = COLORS[error], MARKERS[error]
        plt.plot(curve['size'], curve[f'{ds.metric}_mean'], f'{c}{m}-',
                 label=f'Error {error}%', alpha=0.7, lw=2, ms=7)
        if knees is not None:
            k = knees[knees['error'] == error].iloc[0]
            plt.plot(k['knee_size'], k[f'knee_{ds.m}'], f'{c}*', markersize=22,
                     label=f"Knee {error}% ({k['knee_size']:.0f}, {k[f'knee_{ds.m}']:.2f})")

    plt.xlabel('Dataset Size', labelpad=10)
    plt.ylabel(METRIC_AXIS[ds.metric], labelpad=10)
    knee_words = '' if knees is None else ' with Knee Points'
    plt.title(f'{ds.label}\n{METHOD_NAMES[method]} {METRIC_TITLES[ds.metric]}'
              f'{knee_words} {where}', pad=16, linespacing=1.3)
    handles, labels = plt.gca().get_legend_handles_labels()
    if legend_cols == 2:  # curves down the left column, their knees beside them
        handles, labels = handles[0::2] + handles[1::2], labels[0::2] + labels[1::2]
    plt.legend(handles, labels, ncol=legend_cols, loc=legend_loc)
    plt.grid(True, alpha=0.3)
    plt.xlim(*xlim)
    plt.ylim(*ylim)
    plt.xticks(np.arange(np.ceil(xlim[0] / x_tick) * x_tick, xlim[1] + 1e-9, x_tick))
    plt.yticks(np.arange(np.ceil(ylim[0] / y_tick) * y_tick, ylim[1] + 1e-9, y_tick))
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def run(ds):
    out_dir = ds.out_dir('mean')
    for method in TYPES:
        all_curves, all_knees = [], []
        for lang, csv_file in ds.files(method):
            df = pd.read_csv(csv_file)
            curves = curve_stats(df, ds.metrics)
            knees = knee_stats(ds, df, curves)
            plot(ds, curves, knees, method, f'in {display_name(lang)}',
                 out_dir / file_name(ds, lang, method, 'knee_points'))

            for table in (curves, knees):
                table.insert(0, 'lang', lang)
                table.insert(1, 'method', method)
            all_curves.append(curves)
            all_knees.append(knees)

            print(f'{ds.key} {lang:16s} {method:6s} knees ' + '  '.join(
                f"{k.error}%:{k.knee_size:.0f}(sd {k.run_knee_size_std:.0f})"
                for k in knees.itertuples()))

        slug = METHOD_SLUGS[method]
        pd.concat(all_curves).to_csv(out_dir / f'{ds.key}_curve_stats_{slug}.csv', index=False)
        pd.concat(all_knees).to_csv(out_dir / f'{ds.key}_knee_stats_{slug}.csv', index=False)
        print(f'-> {out_dir}\n')


if __name__ == '__main__':
    for ds in selected_datasets():
        run(ds)
