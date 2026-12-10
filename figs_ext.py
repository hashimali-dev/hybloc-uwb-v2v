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


# Methods: fig8_bound.png
# 1. Ego vehicle without V2V, 30 test-set-B runs each: (a) no-NLOS sweep runs; (b) nominal core runs, where the bound uses only the LOS ranges (oracle).
# 2. Lines: root-mean-square horizontal error over the 30 runs at each epoch, for each filter; black: posterior Cramer-Rao bound (Tichavsky recursion, true odometry noise, evaluated along each true trajectory; root-mean-square over runs).
# 3. Log axis. MCC-UKF in (b) is dominated by occasional divergences.
Z = np.load(f'{OUT}/pcrlb_curves.npz'); tt = np.arange(1200) * DT
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, cond, L, ttl in zip(axs, ['nolos', 'nominal_oracle'], 'ab', ['No NLOS', 'Nominal (bound: LOS ranges only)']):
    for m in ['UKF', 'MCC-UKF', 'UKF+G']:
        ax.plot(tt[10:], Z[f'{cond}|{m}'][10:], color=COL[m], lw=1, label=m)
    ax.plot(tt[10:], Z[f'{cond}|bound'][10:], color='k', lw=1.4, label='PCRLB')
    ax.set_yscale('log'); logfmt(ax.yaxis); ax.set_xlabel('Time (s)'); ax.set_title(ttl, loc='left'); panel_letter(ax, L)
axs[0].set_ylabel('RMS horizontal error (m)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(); fig.subplots_adjust(top=0.8)
finish(fig, 'fig8_bound', 7.2)

# Methods: fig9_empirical_errors.png
# 1. Test set D: anchor ranges with LOS noise and NLOS biases resampled from the UTIL UWB identification data (all six obstacle materials, or metal only); 50 runs per condition.
# 2. Bars: mean over runs of the per-run 95th-percentile horizontal error; whiskers: 95 % bootstrap CI.
S = pd.read_csv(f'{OUT}/testD_summary.csv')
conds = ['all_nominal', 'all_heavy', 'all_egoout', 'metal_nominal', 'metal_heavy', 'metal_egoout']
labs = ['All, nominal', 'All, heavy', 'All, ego outage', 'Metal, nominal', 'Metal, heavy', 'Metal, ego outage']
ms = ['UKF+G', 'MCC-UKF', 'CI-accept', 'HybLoc']; w = 0.2
fig, ax = plt.subplots(figsize=(7.2, 2.7))
for i, m in enumerate(ms):
    sub = S[S.method == m].set_index('cond').loc[conds]
    x = np.arange(len(conds)) + (i - 1.5) * w
    ax.bar(x, sub.p95_mean, w, color=COL[m], label=m)
    ax.errorbar(x, sub.p95_mean, yerr=[sub.p95_mean - sub.p95_lo, sub.p95_hi - sub.p95_mean], fmt='none', ecolor='0.2', lw=0.7, capsize=1.5)
ax.set_xticks(range(len(conds))); ax.set_xticklabels(labs); ax.set_ylabel('95th-pct. error (m)')
ax.legend(fontsize=7, ncol=4, loc='upper left', frameon=False)
fig.tight_layout()
finish(fig, 'fig9_empirical_errors', 7.2)
print(checks)
