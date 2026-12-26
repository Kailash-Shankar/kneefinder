import numpy as np
import pandas as pd
from kneefinder import KneeFinder
import matplotlib.pyplot as plt
from pathlib import Path

X_AXIS_MAX = 5000
Y_AXIS_MAX = 100
X_TICK_INTERVAL = 500
Y_TICK_INTERVAL = 10
RANDOM_CSV_SUFFIX = '_results_random.csv'
AL_CSV_SUFFIX = '_results_al.csv'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})

type = 'al'
model = 'crf'

if type == 'random':
    CSV_SUFFIX = RANDOM_CSV_SUFFIX
    name = 'Random Sampling'
elif type == 'al':
    CSV_SUFFIX = AL_CSV_SUFFIX
    name = 'Active Learning'

error_cols = {'F1': 0, 'F1.1': 10, 'F1.2': 20, 'F1.3': 30, 'F1.4': 40, 'F1.5': 50}
colors = {0: 'b', 10: 'y', 20: 'g', 30: 'r', 40: 'm', 50: 'c'}
markers = {0: 'o', 10: 's', 20: '^', 30: 'd', 40: 'v', 50: 'h'}

# Collect every language's curve for this model, skipping any previously written mean
dfs = {}
for csv_file in sorted(Path(f'./data/{model}').glob(f'*{CSV_SUFFIX}')):
    lang = csv_file.name.removesuffix(CSV_SUFFIX)
    if lang == 'mean':
        continue
    dfs[lang] = pd.read_csv(csv_file, skiprows=1)

print(f"Averaging {len(dfs)} languages for {model}: {', '.join(dfs)}")

# Build average curve per error level
avg_curves = {}
for col, error in error_cols.items():
    combined = pd.DataFrame({lang: df.set_index('dataset size')[col] for lang, df in dfs.items()})
    avg_curves[error] = combined.mean(axis=1)  # NaN-aware mean

plt.figure(figsize=(12, 8))

for error, avg_series in avg_curves.items():
    data_x = avg_series.index.values
    data_y = avg_series.values

    # Drop NaNs for KneeFinder
    mask = ~np.isnan(data_y)
    x_clean = data_x[mask]
    y_clean = data_y[mask]

    kf = KneeFinder(x_clean, y_clean)
    knee_x, knee_y = kf.find_knee()

    c = colors[error]
    m = markers[error]
    plt.plot(data_x, data_y, f'{c}{m}-', label=f'Error {error}%', alpha=0.7)
    plt.plot(knee_x, knee_y, f'{c}*', markersize=15, label=f'Knee {error}% ({knee_x}, {knee_y:.2f})')

    print(f"Error {error} - Knee point: select_size={knee_x}, F1={knee_y:.2f}")

plt.xlabel('Dataset Size')
plt.ylabel('F1 Score')
plt.title(f'Mean {name} F1 Scores with Knee Points across all languages for {model}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, X_AXIS_MAX)
plt.ylim(0, Y_AXIS_MAX)
plt.xticks(np.arange(0, X_AXIS_MAX + X_TICK_INTERVAL, X_TICK_INTERVAL))
plt.yticks(np.arange(0, Y_AXIS_MAX + Y_TICK_INTERVAL, Y_TICK_INTERVAL))
plt.tight_layout()
plt.savefig(f'./knee_points/{model}/mean_{type}_knee_points.png', dpi=300, bbox_inches='tight')
plt.close()
