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

type = 'random'
model = 'transformer_tiny'
lang = ''

if type == 'random':
    CSV_SUFFIX = RANDOM_CSV_SUFFIX
    name = 'Random Sampling'
elif type == 'al':
    CSV_SUFFIX = AL_CSV_SUFFIX
    name = 'Active Learning'




for csv_file in sorted(Path(f'./data/{model}').glob(f'*{lang}{CSV_SUFFIX}')):
    lang = csv_file.name.removesuffix(CSV_SUFFIX)
    df = pd.read_csv(csv_file, skiprows=1)




    data_x = df['dataset size'].values

    data_y_error0 = df['F1'].values
    data_y_error10 = df['F1.1'].values
    data_y_error20 = df['F1.2'].values
    data_y_error30 = df['F1.3'].values
    data_y_error40 = df['F1.4'].values
    data_y_error50 = df['F1.5'].values

    kf_0 = KneeFinder(data_x, data_y_error0)

    knee_x_0, knee_y_0 = kf_0.find_knee()

    kf_10 = KneeFinder(data_x, data_y_error10)

    knee_x_10, knee_y_10 = kf_10.find_knee()

    kf_20 = KneeFinder(data_x, data_y_error20)

    knee_x_20, knee_y_20 = kf_20.find_knee()

    kf_30 = KneeFinder(data_x, data_y_error30)

    knee_x_30, knee_y_30 = kf_30.find_knee()

    kf_40 = KneeFinder(data_x, data_y_error40)

    knee_x_40, knee_y_40 = kf_40.find_knee()

    kf_50 = KneeFinder(data_x, data_y_error50)

    knee_x_50, knee_y_50 = kf_50.find_knee()


    print(f"\nError 0 - Knee point: select_size={knee_x_0}, F1={knee_y_0}")
    print(f"\nError 10 - Knee point: select_size={knee_x_10}, F1={knee_y_10}")
    print(f"\nError 20 - Knee point: select_size={knee_x_20}, F1={knee_y_20}")
    print(f"\nError 30 - Knee point: select_size={knee_x_30}, F1={knee_y_30}")
    print(f"\nError 40 - Knee point: select_size={knee_x_40}, F1={knee_y_40}")
    print(f"\nError 50 - Knee point: select_size={knee_x_50}, F1={knee_y_50}")

    # plotting to check the results
    plt.figure(figsize=(12, 8))
    plt.plot(data_x, data_y_error0, 'bo-', label='Error 0%', alpha=0.7)
    plt.plot(knee_x_0, knee_y_0, 'b*', markersize=15, label=f'Knee 0% ({knee_x_0}, {knee_y_0:.2f})')

    plt.plot(data_x, data_y_error10, 'sy-', label='Error 10%', alpha=0.7)
    plt.plot(knee_x_10, knee_y_10, 'y*', markersize=15, label=f'Knee 10% ({knee_x_10}, {knee_y_10:.2f})')

    plt.plot(data_x, data_y_error20, 'g^-', label='Error 20%', alpha=0.7)
    plt.plot(knee_x_20, knee_y_20, 'g*', markersize=15, label=f'Knee 20% ({knee_x_20}, {knee_y_20:.2f})')

    plt.plot(data_x, data_y_error30, 'rd-', label='Error 30%', alpha=0.7)
    plt.plot(knee_x_30, knee_y_30, 'r*', markersize=15, label=f'Knee 30% ({knee_x_30}, {knee_y_30:.2f})')

    plt.plot(data_x, data_y_error40, 'mv-', label='Error 40%', alpha=0.7)
    plt.plot(knee_x_40, knee_y_40, 'm*', markersize=15, label=f'Knee 40% ({knee_x_40}, {knee_y_40:.2f})')

    plt.plot(data_x, data_y_error50, 'ch-', label='Error 50%', alpha=0.7)
    plt.plot(knee_x_50, knee_y_50, 'c*', markersize=15, label=f'Knee 50% ({knee_x_50}, {knee_y_50:.2f})')

    plt.xlabel('Dataset Size')
    plt.ylabel('F1 Score')
    plt.title(f'{name} F1 Scores with Knee Points in {lang.capitalize()}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, X_AXIS_MAX)
    plt.ylim(0, Y_AXIS_MAX)
    plt.xticks(np.arange(0, X_AXIS_MAX + X_TICK_INTERVAL, X_TICK_INTERVAL))
    plt.yticks(np.arange(0, Y_AXIS_MAX + Y_TICK_INTERVAL, Y_TICK_INTERVAL))
    plt.tight_layout()
    plt.savefig(f'./knee_points/{model}/{lang}_{type}_knee_points.png', dpi=300, bbox_inches='tight')
    plt.close()
