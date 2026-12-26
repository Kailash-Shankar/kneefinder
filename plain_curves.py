"""The regular (fixed-axis, non-walkthrough) graphs without knee points.

Usage: python plain_curves.py [dataset ...]   (see mean_knee.py; default: all)

Same curves, colours, markers and 0-5000 x 0-100 axes as the knee-point graphs from
mean_knee.py and all_languages_knee.py, with the knee stars, their legend entries and
"with Knee Points" in the title left out. Writes to knee_points/{dataset}/:
  mean_curves/{dataset}_{lang}_{method}_curves.png                one per language
  all_languages_curves/{dataset}_all_languages_{method}_curves.png  cross-language mean
"""

import pandas as pd
from mean_knee import (TYPES, selected_datasets, curve_stats, plot, file_name,
                       display_name)
from all_languages_knee import language_curves, cross_language_curve

for ds in selected_datasets():
    for method in TYPES:
        n = 0
        for lang, csv_file in ds.files(method):
            curves = curve_stats(pd.read_csv(csv_file), ds.metrics)
            plot(ds, curves, None, method, f'in {display_name(lang)}',
                 ds.out_dir('mean_curves') / file_name(ds, lang, method, 'curves'))
            n += 1

        curve, _ = cross_language_curve(ds, language_curves(ds, method))
        plot(ds, curve[curve['kept']], None, method, 'across All Languages',
             ds.out_dir('all_languages_curves') / file_name(ds, 'all_languages', method, 'curves'))
        print(f'{ds.key} {method:6s} {n} language graphs + all languages')
