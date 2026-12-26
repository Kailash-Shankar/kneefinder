"""Walkthrough graphs for one language: the seed-averaged graphs from mean_knee.py,
with both axes fitted to the data instead of the fixed 0-5000 x 0-100 frame.

Usage: python language_walkthrough.py <language> [dataset ...]
  language = file-name form, e.g. turkish, finnish, halh_mongolian
  dataset  = see mean_knee.py; default: all. Datasets without that language are skipped.

Writes knee_points/{dataset}/{language}_walkthrough/{dataset}_{language}_{method}_walkthrough.png
"""

import sys
import pandas as pd
from mean_knee import (TYPES, selected_datasets, curve_stats, knee_stats, plot,
                       fitted_axes, file_name, display_name)


def walkthrough(lang, datasets):
    for ds in datasets:
        for method in TYPES:
            csv_file = dict(ds.files(method)).get(lang)
            if csv_file is None:
                print(f'{ds.key} {method:6s} no {lang} results, skipped')
                continue
            df = pd.read_csv(csv_file)
            curves = curve_stats(df, ds.metrics)
            knees = knee_stats(ds, df, curves)

            axes = fitted_axes(ds, curves)
            out_path = (ds.out_dir(f'{lang}_walkthrough')
                        / file_name(ds, lang, method, 'walkthrough'))
            plot(ds, curves, knees, method, f'in {display_name(lang)}', out_path, **axes)
            print(f"{ds.key} {method:6s} x {axes['xlim']}  y {axes['ylim']}  -> {out_path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    walkthrough(sys.argv[1], selected_datasets(sys.argv[1:]))
