"""Finnish and mean knee-point figures (crf_old), redrawn with larger, clearer text.

Same layout, colours, markers, axes and legend as knee.py; only the typography
(and the line/marker weights so they keep up with it) is scaled up.
"""

import numpy as np
import pandas as pd
from kneefinder import KneeFinder
import matplotlib.pyplot as plt
from pathlib import Path

SOURCE = Path('./data/crf_old')
OUT_DIR = Path('./knee_points/crf_old/clear')
LANGS = ['finnish', 'mean']
TYPES = ['random', 'al']

X_AXIS_MAX = 5000
Y_AXIS_MAX = 100
X_TICK_INTERVAL = 500
Y_TICK_INTERVAL = 10

METHOD_NAMES = {'random': 'Random Sampling', 'al': 'Active Learning'}
ERROR_COLS = {'F1': 0, 'F1.1': 10, 'F1.2': 20, 'F1.3': 30, 'F1.4': 40, 'F1.5': 50}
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

OUT_DIR.mkdir(parents=True, exist_ok=True)

for lang in LANGS:
    for method in TYPES:
        df = pd.read_csv(SOURCE / f'{lang}_results_{method}.csv', skiprows=1)
        data_x = df['dataset size'].values

        plt.figure(figsize=(16, 11))
        for col, error in ERROR_COLS.items():
            data_y = df[col].values
            knee_x, knee_y = KneeFinder(data_x, data_y).find_knee()
            c, m = COLORS[error], MARKERS[error]
            plt.plot(data_x, data_y, f'{c}{m}-', label=f'Error {error}%', alpha=0.7,
                     lw=2, ms=7)
            plt.plot(knee_x, knee_y, f'{c}*', markersize=22,
                     label=f'Knee {error}% ({knee_x:.0f}, {knee_y:.2f})')
            print(f'{lang} {method} error {error}: knee {knee_x:.0f}, F1 {knee_y:.2f}')

        plt.xlabel('Dataset Size', labelpad=10)
        plt.ylabel('F1 Score', labelpad=10)
        plt.title(f'{METHOD_NAMES[method]} F1 Scores with Knee Points in {lang.capitalize()}',
                  pad=16)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, X_AXIS_MAX)
        plt.ylim(0, Y_AXIS_MAX)
        plt.xticks(np.arange(0, X_AXIS_MAX + X_TICK_INTERVAL, X_TICK_INTERVAL))
        plt.yticks(np.arange(0, Y_AXIS_MAX + Y_TICK_INTERVAL, Y_TICK_INTERVAL))
        plt.tight_layout()
        plt.savefig(OUT_DIR / f'{lang}_{method}_knee_points.png', dpi=300, bbox_inches='tight')
        plt.close()
