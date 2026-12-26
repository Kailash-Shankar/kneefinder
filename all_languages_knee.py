"""Mean knee-point graphs across all languages of one dataset.

Usage: python all_languages_knee.py [dataset ...]   (see mean_knee.py; default: all)

1. Each language's runs are averaged over initial and error seeds (as in mean_knee.py).
2. Those per-language curves are averaged across languages at every dataset size.
3. A dataset size is kept only while at least MIN_LANG_SHARE of the languages still
   have data there. Languages stop at very different sizes, so without this cut the
   average would be taken over fewer and fewer languages as size grows, and the
   curve would jump each time one drops out.

Scores are F1 for segmentation and accuracy for inflection ({metric} below).
Tables written to knee_points/{dataset}/all_languages/:
  {dataset}_all_languages_curve_{method}.csv  per error x size: n_langs, mean score
                                              across languages, std across languages, kept
  {dataset}_all_languages_knee_{method}.csv   per error: knee of the cross-language
                                              curve, plus mean / std / min / max of the
                                              languages' own knees
"""

import numpy as np
import pandas as pd
from mean_knee import (TYPES, METHOD_SLUGS, selected_datasets, curve_stats, knee_of,
                       plot, fitted_axes, file_name)

MIN_LANG_SHARE = 0.5


def language_curves(ds, method):
    """Seed-averaged score for every language: error x size rows, one column per language."""
    curves = {lang: curve_stats(pd.read_csv(csv_file), ds.metrics)
                    .set_index(['error', 'size'])[f'{ds.metric}_mean']
              for lang, csv_file in ds.files(method)}
    return pd.concat(curves, axis=1).sort_index()  # keeps the (error, size) index names


def cross_language_curve(ds, per_lang):
    """Mean / std across languages at every (error, size), flagged kept where at least
    MIN_LANG_SHARE of the languages have data."""
    min_langs = int(np.ceil(MIN_LANG_SHARE * per_lang.shape[1]))
    curve = pd.DataFrame({
        'n_langs': per_lang.notna().sum(axis=1),
        f'{ds.metric}_mean': per_lang.mean(axis=1),
        f'{ds.metric}_std': per_lang.std(axis=1, ddof=1),
    }).reset_index()
    curve['kept'] = curve['n_langs'] >= min_langs
    return curve, min_langs


def main():
    for ds in selected_datasets():
        out_dir = ds.out_dir('all_languages')
        for method in TYPES:
            per_lang = language_curves(ds, method)
            n_langs_total = per_lang.shape[1]
            curve, min_langs = cross_language_curve(ds, per_lang)
            kept = curve[curve['kept']]

            knee_rows = []
            for error, grp in kept.groupby('error'):
                grp = grp.sort_values('size')
                knee_x, knee_y = knee_of(grp['size'], grp[f'{ds.metric}_mean'])
                lang_knees = np.array([
                    knee_of(per_lang.loc[error, lang].dropna().index,
                            per_lang.loc[error, lang].dropna().values)[0]
                    for lang in per_lang.columns])
                knee_rows.append({
                    'error': error, 'knee_size': knee_x, f'knee_{ds.m}': knee_y,
                    'n_langs': n_langs_total, 'cutoff_size': grp['size'].max(),
                    'lang_knee_size_mean': lang_knees.mean(),
                    'lang_knee_size_std': lang_knees.std(ddof=1),
                    'lang_knee_size_min': lang_knees.min(),
                    'lang_knee_size_max': lang_knees.max(),
                })
            knees = pd.DataFrame(knee_rows)

            where = 'across All Languages'
            plot(ds, kept, knees, method, where,
                 out_dir / file_name(ds, 'all_languages', method, 'knee_points'))
            plot(ds, kept, knees, method, where,  # walkthrough: both axes fitted to the data
                 out_dir / file_name(ds, 'all_languages', method, 'walkthrough'),
                 **fitted_axes(ds, kept))

            slug = METHOD_SLUGS[method]
            curve.to_csv(out_dir / f'{ds.key}_all_languages_curve_{slug}.csv', index=False)
            knees.to_csv(out_dir / f'{ds.key}_all_languages_knee_{slug}.csv', index=False)

            print(f'{ds.key} {method:6s} {n_langs_total} languages, kept sizes with >= '
                  f'{min_langs} (up to {kept["size"].max()})')
            for k in knees.itertuples():
                print(f'   error {k.error:2d}%: knee {k.knee_size:.0f}, '
                      f'{ds.metric} {getattr(k, f"knee_{ds.m}"):.2f} | '
                      f'language knees {k.lang_knee_size_mean:.0f} +/- {k.lang_knee_size_std:.0f}')


if __name__ == '__main__':
    main()
