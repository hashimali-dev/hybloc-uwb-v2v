from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, pickle, matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
from matplotlib.patches import FancyBboxPatch
exec(open(HERE / 'hybloc_v3.py').read())
apply_figure_style()
OUT = str(RESULTS)
cache = CACHE
pooled = pickle.load(open(cache / 'v3B_pooled.pkl', 'rb'))
df = pd.read_csv(f'{OUT}/per_run_metrics.csv')
COL = {'LS': '#9e9e9e', 'EKF': '#c2a5cf', 'UKF': '#7b3294', 'MCC-UKF': '#1b7837', 'UKF+G': '#4393c3',
       'CI-accept': '#f4a582', 'CI-plain': '#b2182b', 'HybLoc': '#d95f02',
       'none': '#4393c3', 'naive': '#7b3294', 'ci': '#b2182b', 'hybloc': '#d95f02'}
fmt = FuncFormatter(lambda v, _: f'{v:g}')
def logfmt(axis): axis.set_major_formatter(fmt); axis.set_minor_formatter(NullFormatter())
checks = {}
def finish(fig, name, w):
    fig.savefig(f'{OUT}/{name}.png'); f = render_check(fig, final_width_in=w, min_pt=7)
    checks[name] = {k: v for k, v in f.items() if v}; plt.close(fig)



# Methods: graphical_abstract.png
# 1. Confirmatory test set E (protocol written before the runs): anchor-range errors resampled from UTIL DW1000 measurements behind metal obstacles (i.i.d.), 50 runs per condition.
# 2. Bars: mean over runs of the per-run 95th-percentile horizontal error; whiskers: 95 % bootstrap CI.
S = pd.read_csv(f'{OUT}/testE_summary.csv')
conds = [('E1_metal_nominal', 'Anchors visible'), ('E1_metal_egoout', 'Ego vehicle loses anchors')]
ms = [('UKF+G', 'Gated UKF'), ('MCC-UKF', 'MCC-UKF'), ('HybLoc', 'HybLoc (gate + V2V)'), ('MCC-HybLoc', 'MCC-HybLoc (MCC + V2V)')]
cols = [COL['UKF+G'], COL['MCC-UKF'], COL['HybLoc'], '#4d004b']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, (c, t), L in zip(axs, conds, 'ab'):
    sub = S[S.cond == c].set_index('method')
    for i, ((m, lab), col) in enumerate(zip(ms, cols)):
        r = sub.loc[m]
        ax.bar(i, r.p95_mean, 0.7, color=col, label=lab)
        ax.errorbar(i, r.p95_mean, yerr=[[r.p95_mean - r.p95_lo], [r.p95_hi - r.p95_mean]], fmt='none', ecolor='0.2', lw=0.8, capsize=2)
    ax.set_xticks([]); ax.set_title(t, loc='left'); panel_letter(ax, L)
axs[0].set_ylabel('95th-pct. error (m)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(); fig.subplots_adjust(bottom=0.16)
finish(fig, 'graphical_abstract', 7.2)
print(checks)
