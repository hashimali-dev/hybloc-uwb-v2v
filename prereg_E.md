# Internal protocol for test set E (written before any run; 2026-12-10, 20:20 UTC+3)

Not externally registered. No estimator parameter is tuned; results are reported whatever they show.

## Purpose
1. Confirm, on new seeds, the exploratory finding of Section VI-I (MCC-HybLoc).
2. Test whether the measured-error conclusions survive temporally correlated errors with position-specific offsets (reviewer request).
3. Add a Huber-based UKF as a further robust baseline (standard constant c = 1.345, not tuned).

## Conditions and seeds
- E1, i.i.d. measured errors exactly as in test set D: {all, metal} x {nominal, heavy (p_NLOS 0.30), ego outage}; 50 runs each; seeds 6,000,000 + 10,000*i + r.
- E2, synthetic errors exactly as in test set B core: {nominal, heavy NLOS, full outage, ego outage}; 100 runs each; seeds 6,500,000 + 10,000*i + r.
- E3, block-resampled measured errors (make_pools_seq.py): each anchor's LOS noise is a contiguous sequence from one randomly chosen LOS file in recorded order (per-file offsets kept, global median removed, scaled 1/sqrt 2); each NLOS episode a contiguous sequence from one file of a uniformly chosen material (or metal only); same Markov process; {all, metal} x {nominal, heavy, ego outage}; 50 runs each; seeds 7,000,000 + 10,000*i + r. The sampling rate of the UTIL sequences is not documented in the data files, so recorded order is mapped to the 10 Hz epochs.

## Methods
UKF+G, MCC-UKF, Huber-UKF, CI-accept, HybLoc, MCC-HybLoc (MCC-UKF anchor update + HybLoc's loop-free V2V update, exactly as in Section VI-I; neighbours' local filters are UKF+G as before).

## Hypotheses (paired two-sided Wilcoxon signed-rank on per-run 95th-percentile error, as in Section V-F; the direction is stated; Holm correction within each family)
- H1 (family of 8, Holm over 8): E1-all-nominal, E1-metal-nominal, E3-all-nominal, E3-metal-nominal, E1-all-heavy, E1-metal-heavy, E3-all-heavy, E3-metal-heavy (8 tests): MCC-HybLoc < HybLoc.
- H2 (family of 5): ego-outage conditions E1-all, E1-metal, E2, E3-all, E3-metal: MCC-HybLoc < MCC-UKF.
- H3 (descriptive): number of runs with maximum error > 1 m and > 5 m for every method and condition, in particular MCC-HybLoc in E2.
Pre-specified secondary comparisons (two-sided, Holm within each, with the paired-difference bootstrap 95 % CI):
- S1: MCC-HybLoc vs MCC-UKF in every nominal and heavy condition of E1 and E3 (8 tests) and in E2 nominal and heavy (2 tests).
- S2: MCC-HybLoc vs HybLoc in every ego-outage condition (E1, E2, E3; 5 tests).
Further descriptive, two-sided, uncorrected: Huber-UKF vs MCC-UKF and vs UKF+G; MCC-HybLoc vs HybLoc in E2.
Metrics also reported: mean and median p95 with bootstrap CI, median ANEES.

## Implementation details fixed before running
- Parameters come from run_ext.BASE (v3_config.json: MCC kernel width 1.0, not the code default 2.0); the measured-error pools of E1 are those of test set D.
- Non-finite errors are set to 1000 m for every method (same rule as test sets B-D).
- E3: each anchor keeps one LOS file for the whole run, so its offset is constant per anchor and run (s.d. 0.039 m, range -0.08 to +0.05 m across files), not varying along the trajectory. LOS files have 1923-2733 samples against 1200 epochs, so a wrap-around discontinuity occurs in many series. The median lag-1 autocorrelation of the LOS sequences is about 0.26, so the per-anchor offset is the main new effect. The CSV files have no time column; mapping recorded order to 10 Hz epochs is an assumption.
- The sequence pools were built and inspected (offset range, lag autocorrelation) before this protocol was frozen. A smoke test of the runner used seeds outside all test sets (1 and 2,000,000).
- Section VI-I stays labelled exploratory; test set E is reported separately as confirmatory, whatever the outcome.
- Split CI is not implemented (dependent/independent covariance bookkeeping in sigma-point filters); this is stated as a limitation, and CI-accept remains the conservative comparator.
- Code hashes (sha256, first 16 hex):
279749a23d9e5550  hybloc_v3.py
1f47629dd7b4b306  run_E.py
5779d1f5864b750e  run_ext.py
3004a262d6c7ceea  make_pools_seq.py
