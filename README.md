# HybLoc — gating versus correntropy in loop-free cooperative UWB localization of vehicles in GNSS-denied car parks

Simulator, estimators, experiment scripts and published per-run results of the article
*"Gating Versus Correntropy in Loop-Free Cooperative UWB Localization of Vehicles in GNSS-Denied Car Parks: A Reproducible Evaluation"*.

The code was written with AI assistance (Claude, Anthropic); see the article's AI-use declaration.

## Contents

| File | Purpose |
|---|---|
| `hybloc_v3.py` | Simulator (car park, vehicles, UWB/odometry/V2V sensing, NLOS) and all estimators (DR, LS, EKF, UKF, MCC-UKF, UKF+G, CI, HybLoc) |
| `hybloc_ext.py` | Centralized reference filter and posterior Cramér–Rao bound |
| `tune_v3.py` | Tuning set (seeds 900,000+) |
| `run_v3.py`, `run_net.py` | Test set B: core scenarios, sweeps (2,000,000+ / 2,500,000+) and network experiment (3,000,000+) |
| `run_stress.py` | Test set C: stress tests and ablations (4,000,000+) |
| `run_ext.py` | Protocol `prereg_D.md`: test set D (5,000,000+), centralized reference, PCRLB |
| `run_ext2.py` | Exploratory: centralized reference with matched information, MCC-HybLoc |
| `run_G.py`, `run_G3.py`, `analyse_G*.py` | Protocol `prereg_G.md`: MCC safeguard (design 9,000,000+, test 9,500,000+) and cooperative Cramér–Rao bound |
| `fetch_lucoop.py`, `analyse_L1.py`, `run_L.py`, `analyse_L.py`, `run_L_post.py` | Protocol `prereg_L.md`: real vehicular UWB range residuals from the public LUCOOP dataset (downloaded, not redistributed), network runs with real V2V errors (10,000,000+) and post hoc sensitivity analyses |
| `run_F.py`, `analyse_F.py` | Protocol `prereg_F.md`: MCC in every vehicle (test-E seeds) and bias sweep (8,000,000+) |
| `run_E.py`, `analyse_E.py` | Protocol `prereg_E.md`: confirmatory test set E (6,000,000+ / 6,500,000+ / 7,000,000+), Huber-UKF |
| `analyse_*.py`, `figs_*.py` | Tables (CSV) and figures |
| `make_pools.py`, `check_obstacles.py` | Derive the empirical UWB error pools from the UTIL dataset, and check the obstacle geometry |
| `compare_repro.py` | Compare a re-run with `results_published/` |
| `results_published/` | Per-run results, summaries and figures as published |

## Reproduce everything

```bash
python -m pip install -r requirements.txt
# optional, for test set D and the PCRLB/centralized analyses (about 1.9 GB download):
#   download dataset.7z from https://github.com/utiasDSL/util-uwb-dataset/releases (tag dataset-v1.0)
#   extract dataset/identification-dataset, then:
python make_pools.py <path>/identification-dataset data_util/pools
python make_pools_seq.py <path>/identification-dataset data_util/pools
python check_obstacles.py <path>/identification-dataset
./run_all.sh          # several hours on 2 cores; checkpoints let you stop and resume
```

Protocol L uses the LUCOOP dataset (Axmann et al., IEEE IV 2023, doi:10.1109/IV55152.2023.10186693; data DOI 10.25835/75o9yrc0;
licence CC BY-NC 3.0). `fetch_lucoop.py` downloads only the UWB log, trajectories and transformations (about 35 MB, checksums
verified) into `data_lucoop/`; neither the data nor the derived residual pools are redistributed here. Only aggregate
statistics (`results_published/testL1_summary.json`) and simulation results are published.

```bash
python fetch_lucoop.py && python analyse_L1.py data_lucoop/x results/L1
```

`run_all.sh` writes raw rows to `work/.cache/`, tables and figures to `results/`, and `results/reproduction_report.json`,
which lists for every experiment the number of matched runs and the largest absolute difference from `results_published/`.
On the machine used for the article the re-run was exact. Between computing environments, floating-point differences of
about 1e-12 can change the course of runs in which a CI baseline diverges; all other values agree to within 1e-9.

Environment of the article: Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11, Linux, 2 CPU cores.

## Data

The UTIL UWB dataset (Zhao et al., *IJRR* 43(10), 2024, doi:10.1177/02783649241230640) is not redistributed here;
`make_pools.py` derives the error pools from your own download. Please cite the dataset if you use test set D.

## Figure numbering

In the article: `fig7_network.png` = Fig. 6, `fig6_ego_outage_timeline.png` = Fig. 7,
`fig9_empirical_errors.png` = Fig. 8, `fig8_bound.png` = Fig. 9.

## Licence

MIT (see `LICENSE`). Change it before publishing if your institution requires another licence.
