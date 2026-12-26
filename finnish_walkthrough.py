"""Finnish walkthrough graphs (see language_walkthrough.py).

Usage: python finnish_walkthrough.py [dataset ...]   (see mean_knee.py; default: all)
Datasets without Finnish results (inflection) are skipped.
"""

from mean_knee import selected_datasets
from language_walkthrough import walkthrough

walkthrough('finnish', selected_datasets())
