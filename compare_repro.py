"""Compare a re-run (rows in work/.cache) with the published per-run results in results_published/.
Run after run_all.sh. Prints, per file, the number of rows and the largest difference relative to max(1, |published value|)
(run-time columns excluded). CSV storage limits agreement to about 1e-15 relative."""
import json, numpy as np, pandas as pd
from paths import CACHE, PUBLISHED, RESULTS

CHECKS = [  # (raw rows in work/.cache, published per-run CSV, key columns, filter on published CSV)
    ('v3B_rows.json', 'per_run_metrics.csv', ['group', 'scenario', 'run', 'method'], None),
    ('net_rows.json', 'network_per_run.csv', ['scenario', 'run', 'mode', 'vehicle'], None),
    ('stress_rows.json', 'stress_per_run.csv', ['variant', 'run', 'method'], None),
    ('ext_rows.json', 'testD_per_run.csv', ['cond', 'run', 'method'], ('kind', 'D')),
    ('ext_rows.json', 'network_with_central_per_run.csv', ['scenario', 'run', 'mode', 'vehicle'], ('kind', 'CEN')),
    ('ext2_rows.json', 'network_with_central_per_run.csv', ['scenario', 'run', 'mode', 'vehicle'], ('kind', 'CENM')),
    ('ext2_rows.json', 'mcc_hybloc_per_run.csv', ['kind', 'cond', 'run', 'method'], ('kind', ('MHB', 'MHD'))),
]
METRICS = ['rmse', 'median', 'p95', 'max', 'anees', 'corr_los']
report = []
for raw, pub, keys, filt in CHECKS:
    try:
        b = pd.DataFrame(json.load(open(CACHE / raw)))
        if filt:
            col, val = filt; b = b[b[col].isin(val if isinstance(val, tuple) else (val,))]
        a = pd.read_csv(PUBLISHED / pub)
        mode = {'CEN': 'central', 'CENM': 'central_matched'}.get(filt[1] if filt and isinstance(filt[1], str) else '', None)
        if mode:
            a = a[a['mode'] == mode]
        m = a.merge(b, on=keys, suffixes=('_pub', '_new'))
        cols = [c for c in METRICS if f'{c}_pub' in m and f'{c}_new' in m]
        diff = {c: float(np.nanmax(np.abs(m[f'{c}_pub'].astype(float) - m[f'{c}_new'].astype(float))
                               / np.maximum(1.0, np.abs(m[f'{c}_pub'].astype(float))))) for c in cols}
        report.append(dict(raw=raw, published=pub, part=str(filt[1]) if filt else '', rows_published=len(a), rows_new=len(b),
                           rows_matched=len(m), max_rel_diff=max(diff.values()) if diff else None))
    except FileNotFoundError as ex:
        report.append(dict(raw=raw, published=pub, part=str(filt[1]) if filt else '', missing=str(ex.filename)))
json.dump(report, open(RESULTS / 'reproduction_report.json', 'w'), indent=1)
for r in report:
    print(r)
