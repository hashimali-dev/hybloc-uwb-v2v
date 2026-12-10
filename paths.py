"""Folders used by all scripts. Override with environment variables:
HYBLOC_WORK  (checkpoints and raw per-run rows, default ./work)
HYBLOC_POOLS (empirical error pools from make_pools.py, default ./data_util/pools)"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('HYBLOC_WORK', HERE / 'work'))
CACHE = WORK / '.cache'
RESULTS = HERE / 'results'
PUBLISHED = HERE / 'results_published'
POOLS = Path(os.environ.get('HYBLOC_POOLS', HERE / 'data_util' / 'pools'))
for d in (CACHE, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
