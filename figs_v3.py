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

# Methods: fig1_scenario.png
# 1. Draws the simulated single-level car park of hybloc_v3.py: 8 UWB anchors on the walls (60 m x 40 m).
# 2. Ego route: closed loop driven at 4 m/s; the six neighbour routes used in the neighbour-count sweep (followers, opposite direction, inner lane, two parked cars).
# 3. The highlighted segment is where the ego drives during the 50-80 s outage window.
t, ego, nbs = trajectories(120.0)
fig, ax = plt.subplots(figsize=(3.5, 3.3))
ax.plot(*ego[t < 34].T, color='0.25', lw=1.3, label='Ego route (also followers)')
o = (t >= 50) & (t < 80); ax.plot(*ego[o].T, color='#d95f02', lw=3, alpha=0.55, label='Ego during outage window')
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(30 + 14 * np.cos(th), 20 + 8 * np.sin(th), color='#1b9e77', lw=1, ls='--', label='Inner-lane neighbour')
ax.plot([30, 10], [3, 36], 's', color='#1b9e77', ms=5, ls='none', label='Parked neighbours')
ax.plot(*ANCH.T, '^', color='#7570b3', ms=6, ls='none', label='UWB anchor')
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_aspect('equal'); ax.set_xlim(-3, 63); ax.set_ylim(-3, 43)
fig.legend(loc='lower center', ncol=2, fontsize=7, handlelength=1.5, bbox_to_anchor=(0.55, 0.0))
fig.subplots_adjust(bottom=0.34)
finish(fig, 'fig1_scenario', 3.5)

# Methods: fig2_architecture.png
# 1. Block diagram of one HybLoc epoch in one vehicle as described in Section IV (no data): two independent filters on the same odometry and anchor ranges; only the local one is broadcast, only the cooperative one uses V2V.
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5', fc=fc, ec='0.3', lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)
def arr(x0, y0, x1, y1, c='0.25'):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=0.9, color=c))
box(1, 31, 15, 8, 'Odometer + gyro\n$\\mathbf{u}_k$', '#eef3fb')
box(1, 18, 15, 8, 'UWB anchor\nranges $d_{i,k}$', '#eef3fb')
box(1, 2, 15, 9, "Neighbours' local\nbeacons + V2V\nranges $\\rho_j$", '#eef3fb')
ax.add_patch(FancyBboxPatch((22, 30.5), 76, 12, boxstyle='round,pad=0.4', fc='none', ec='#4393c3', lw=1, ls='--'))
ax.text(23, 40.9, 'Local filter (broadcast only)', fontsize=7, color='#2166ac')
box(24, 32, 13, 6.5, 'UKF prediction', '#fff4e6'); box(42, 32, 15, 6.5, '$\\chi^2$ gate +\nre-acquisition', '#fff4e6')
box(62, 32, 12, 6.5, 'Anchor\nupdate', '#fff4e6'); box(80, 32, 16, 6.5, 'Broadcast\nbeacon', '#e8f5e9')
ax.add_patch(FancyBboxPatch((22, 1.5), 76, 24.5, boxstyle='round,pad=0.4', fc='none', ec='#d95f02', lw=1, ls='--'))
ax.text(23, 24.4, 'Cooperative filter (vehicle output)', fontsize=7, color='#b35806')
box(24, 15, 13, 6.5, 'UKF prediction', '#fff4e6'); box(42, 15, 15, 6.5, '$\\chi^2$ gate +\nre-acquisition', '#fff4e6')
box(62, 15, 12, 6.5, 'Anchor\nupdate', '#fff4e6')
box(80, 13.5, 16, 9.5, 'V2V: extrapolate,\n$\\chi^2$ gate, update,\ncorrection check', '#fff4e6', fs=6.5)
box(80, 3, 16, 6, 'Output $\\hat{\\mathbf{p}}_k, \\mathbf{P}_k$', '#e8f5e9')
for y in (35.2, 18.2):
    arr(37.6, y, 41.4, y); arr(57.6, y, 61.4, y); arr(74.6, y, 79.4, y)
arr(88, 12.9, 88, 9.6)
arr(16.6, 35, 21.4, 35); arr(16.6, 22, 21.4, 22)
ax.text(19, 27.5, 'both\nfilters', fontsize=6, ha='center', va='center', color='0.35')
arr(16.6, 6.5, 79.4, 15.5, '#b35806')
finish(fig, 'fig2_architecture', 7.2)

# Methods: fig3_error_cdf.png
# 1. Horizontal error at every 0.1 s epoch, pooled over the 100 test-set-B runs of each core scenario (hybloc_v3.py).
# 2. Empirical CDF per estimator on a log x axis, 3 mm to 30 m (larger errors fall off the right edge); EKF omitted (coincides with UKF), DR omitted (off scale).
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
titles = {'nominal': 'Nominal', 'heavy_nlos': 'Heavy NLOS', 'full_outage': 'Full outage', 'ego_outage': 'Ego outage'}
for ax, (sc, tt), L in zip(axs, titles.items(), 'abcd'):
    for m in ['LS', 'UKF', 'MCC-UKF', 'UKF+G', 'CI-plain', 'CI-accept', 'HybLoc']:
        e = np.sort(np.concatenate([pooled[sc][r][m] for r in pooled[sc]]))
        ax.plot(e, np.arange(1, e.size + 1) / e.size, color=COL[m], lw=1.9 if m == 'HybLoc' else 1.0, label=m)
    ax.set_xscale('log'); ax.set_xlim(3e-3, 30); logfmt(ax.xaxis); ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    ax.set_title(tt); ax.set_xlabel('Error (m)'); panel_letter(ax, L, dx=-0.12)
axs[0].set_ylabel('Cumulative probability')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=7, fontsize=7, bbox_to_anchor=(0.5, -0.02), handlelength=1.3, columnspacing=0.8)
fig.tight_layout(); fig.subplots_adjust(wspace=0.08, bottom=0.33)
finish(fig, 'fig3_error_cdf', 7.2)

# Methods: fig4_consistency.png
# 1. Median over 100 test-set-B runs of each run's ANEES (position NEES averaged over the run), per estimator and core scenario.
# 2. Log y axis; the dashed line is the value of a consistent 2-D estimator (2); larger = overconfident.
core = df[df.group == 'core']
fig, ax = plt.subplots(figsize=(7.2, 2.6))
ms = ['EKF', 'UKF', 'MCC-UKF', 'UKF+G', 'CI-plain', 'CI-accept', 'HybLoc']; scs = list(titles)
w = 0.11
for i, m in enumerate(ms):
    vals = [core[(core.scenario == s) & (core.method == m)]['anees'].median() for s in scs]
    ax.bar(np.arange(4) + (i - 3) * w, vals, w, color=COL[m], label=m)
ax.axhline(2, color='0.2', ls='--', lw=0.9)
ax.set_yscale('log'); logfmt(ax.yaxis); ax.set_xticks(range(4)); ax.set_xticklabels([titles[s] for s in scs])
ax.set_ylabel('ANEES (median over runs)'); ax.legend(ncol=4, fontsize=7, loc='upper left')
finish(fig, 'fig4_consistency', 7.2)

# Methods: fig5_sweeps.png
# 1. Mean over 30 test-set-B runs of the per-run 95th-percentile horizontal error, for each level of four one-factor sweeps.
# 2. a: NLOS probability (nominal otherwise); b: beacon latency/loss, c: number of neighbours (both under ego-only outage); d: filter noise-scaling factor f on Q and R.
sw = df[df.group == 'sweep'].copy(); sw['f'] = sw.scenario.str.split('|').str[0]
M5 = ['UKF', 'MCC-UKF', 'UKF+G', 'CI-accept', 'HybLoc']
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
spec = [('nlos', 'NLOS probability', lambda s: float(s.split('|')[1])),
        ('latloss', 'Latency (s) / loss', lambda s: int(s.split('|')[1])),
        ('nnb', 'Number of neighbours', lambda s: int(s.split('|')[1])),
        ('mis', 'Noise scaling $f$', lambda s: float(s.split('|')[1]))]
for ax, (f, xl, key), L in zip(axs, spec, 'abcd'):
    g = sw[sw.f == f]
    for m in M5:
        gm = g[g.method == m].groupby('scenario')['p95'].mean()
        xs = sorted(gm.index, key=key)
        ax.plot(range(len(xs)), [gm[x] for x in xs], marker='o', ms=3, color=COL[m], lw=1.6 if m == 'HybLoc' else 1, label=m)
    if f == 'latloss':
        ax.set_xticks(range(4)); ax.set_xticklabels(['0/0', '.1/.1', '.3/.3', '.5/.5'])
    else:
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([f'{key(x):g}' for x in xs])
    ax.set_yscale('log'); logfmt(ax.yaxis); ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
    ax.set_xlabel(xl); panel_letter(ax, L, dx=-0.2, dy=1.08)
axs[0].set_ylabel('95th-pct. error (m)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(); fig.subplots_adjust(wspace=0.45, bottom=0.33)
finish(fig, 'fig5_sweeps', 7.2)

# Methods: fig6_ego_outage_timeline.png
# 1. One test-set-B run (run 0) of the ego-outage scenario: the ego loses all anchor ranges from 50 to 80 s, the neighbours keep theirs.
# 2. Horizontal error over time for UKF+G (no V2V), CI-accept and HybLoc; shaded band = outage; log y axis from 3 mm.
fig, ax = plt.subplots(figsize=(3.5, 2.7))
tt = np.arange(0, 120.0, DT)
ax.axvspan(50, 80, color='0.92', lw=0)
for m in ['UKF+G', 'CI-accept', 'HybLoc']:
    ax.plot(tt, pooled['ego_outage'][0][m], color=COL[m], lw=1.5 if m == 'HybLoc' else 1, label=m)
ax.set_yscale('log'); ax.set_ylim(3e-3, 10); logfmt(ax.yaxis); ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
ax.set_xlabel('Time (s)'); ax.set_ylabel('Horizontal error (m)'); ax.text(65, 5, 'ego outage', ha='center', fontsize=7, color='0.35')
fig.legend(loc='upper center', ncol=3, fontsize=7, bbox_to_anchor=(0.55, 1.02), handlelength=1.3)
fig.subplots_adjust(top=0.86)
finish(fig, 'fig6_ego_outage_timeline', 3.5)

# Methods: fig7_network.png
# 1. Full-network experiment (50 test-set-B runs per scenario): ego + 3 neighbours all cooperate.
# 2. a: mean over runs of the ego's per-run 95th-percentile error (log axis); b: median over runs of the ego's ANEES (linear axis).
# 3. none = no V2V; naive and ci broadcast cooperative estimates (information can circulate); hybloc broadcasts local estimates.
NT = pd.read_csv(f'{OUT}/network_summary.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
scn = ['nominal', 'full_outage', 'ego_outage']; lab = ['Nominal', 'Full outage', 'Ego outage']; w = 0.2
for i, m in enumerate(['none', 'naive', 'ci', 'hybloc']):
    sub = NT[NT['mode'] == m].set_index('scenario').reindex(scn)
    axs[0].bar(np.arange(3) + (i - 1.5) * w, sub['ego_p95'], w, color=COL[m], label=m)
    axs[1].bar(np.arange(3) + (i - 1.5) * w, sub['ego_anees'], w, color=COL[m], label=m)
for ax, yl, L in zip(axs, ['Ego 95th-pct. error (m)', 'Ego ANEES (median)'], 'ab'):
    ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylabel(yl); panel_letter(ax, L)
axs[0].set_yscale('log'); logfmt(axs[0].yaxis); axs[0].yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1]))
axs[1].set_ylim(0, 6.5); axs[1].axhline(2, color='0.2', ls='--', lw=0.9); axs[1].text(-0.45, 2.15, 'consistent = 2', fontsize=7, ha='left')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, ['none (no V2V)', 'naive (looped)', 'CI (looped)', 'HybLoc (loop-free)'], loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(); fig.subplots_adjust(top=0.85)
finish(fig, 'fig7_network', 7.2)
print(checks)
