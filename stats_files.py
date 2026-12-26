"""Statistical-analysis text files in the seg_stats_* format.

Usage: python stats_files.py [model]   model = crf | transformer (reads data/segmentation_{model}),
                                       default crf

Writes two space-separated files to knee_points/{model}/stats/:
  seg_stats_reference_{model}.txt  one row per run: F1 of every initial seed x error
                                   seed at every dataset size. Seed is i<initial>_s<error>,
                                   or just i<initial> at error 0%, which has one error seed.
  seg_stats_analysis_{model}.txt   the same rows averaged over seeds (Seed = average)

Columns: Treebank Task Select_size Method Error Total Model Value Seed Language
Language_Family. Value is F1 / 100. Initial seeds are numbered from 1 (data seed 0 -> i1);
error seeds keep their data numbers.
"""

import sys
import pandas as pd
from pathlib import Path

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'crf'
OUT_DIR = Path(f'./knee_points/{MODEL}/stats')
COLUMNS = ['Treebank', 'Task', 'Select_size', 'Method', 'Error', 'Total', 'Model',
           'Value', 'Seed', 'Language', 'Language_Family']

# data file name -> (Treebank, Language, Language_Family); codes follow seg_stats_*.txt
LANGUAGES = {
    'akan': ('aka', 'Akan', 'Atlantic-Congo'),
    'arapaho': ('arp', 'Arapaho', 'Algic'),
    'english': ('eng', 'English', 'Indo-European'),
    'finnish': ('fin', 'Finnish', 'Uralic'),
    'german': ('deu', 'German', 'Indo-European'),
    'halh_mongolian': ('khk', 'Halh_Mongolian', 'Mongolic'),
    'mongolian': ('khk', 'Halh_Mongolian', 'Mongolic'),
    'hungarian': ('hun', 'Hungarian', 'Uralic'),
    'hupa': ('hup', 'Hupa', 'Athabaskan-Eyak-Tlingit'),
    'indonesian': ('ind', 'Indonesian', 'Austronesian'),
    'latin': ('lat', 'Latin', 'Indo-European'),
    'lezgian': ('lez', 'Lezgian', 'Nakh-Daghestanian'),
    'mexicanero': ('mex', 'Mexicanero', 'Uto-Aztecan'),
    'nahuatl': ('nah', 'Nahuatl', 'Uto-Aztecan'),
    'natugu': ('ntu', 'Natugu', 'Austronesian'),
    'nyangbo': ('nyb', 'Nyangbo', 'Atlantic-Congo'),
    'russian': ('rus', 'Russian', 'Indo-European'),
    'seneca': ('sen', 'Seneca', 'Iroquoian'),
    'shipibo-konibo': ('shi', 'Shipibo-Konibo', 'Panoan'),
    'spanish': ('spa', 'Spanish', 'Indo-European'),
    'swedish': ('swe', 'Swedish', 'Indo-European'),
    'tsez': ('ddo', 'Tsez', 'Nakh-Daghestanian'),
    'turkish': ('tur', 'Turkish', 'Turkic'),
    'uspanteko': ('usp', 'Uspanteko', 'Mayan'),
    'wixarika': ('wix', 'Wixarika', 'Uto-Aztecan'),
}


def run_rows():
    """Every run of every language and method, in the seg_stats column layout."""
    frames = []
    for csv_file in sorted((Path('./data') / f'segmentation_{MODEL}').glob('*_long.csv')):
        df = pd.read_csv(csv_file)
        treebank, language, family = LANGUAGES[df['lang'].iloc[0]]
        seed = 'i' + (df['initial_seed'] + 1).astype(str)
        seed = seed.where(df['error'] == 0, seed + '_s' + df['error_seed'].astype(str))
        frames.append(pd.DataFrame({
            'Treebank': treebank, 'Task': 'seg', 'Select_size': df['select'],
            'Method': df['method'], 'Error': df['error'], 'Total': df['size'],
            'Model': MODEL, 'Value': df['F1'] / 100, 'Seed': seed,
            'Language': language, 'Language_Family': family,
        }))
    return pd.concat(frames, ignore_index=True)


def write(table, path):
    table = table.sort_values(['Treebank', 'Method', 'Error', 'Select_size', 'Seed'])
    table = table.assign(Value=table['Value'].round(6))[COLUMNS]
    table.to_csv(path, sep=' ', index=False, lineterminator='\r\n')


OUT_DIR.mkdir(parents=True, exist_ok=True)
runs = run_rows()
keys = [c for c in COLUMNS if c not in ('Value', 'Seed')]
average = runs.groupby(keys, as_index=False)['Value'].mean().assign(Seed='average')

write(runs, OUT_DIR / f'seg_stats_reference_{MODEL}.txt')
write(average, OUT_DIR / f'seg_stats_analysis_{MODEL}.txt')
print(f'{MODEL}: {len(runs)} run rows, {len(average)} averaged rows, '
      f'{runs["Treebank"].nunique()} languages -> {OUT_DIR}')
