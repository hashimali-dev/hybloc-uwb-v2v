# Internal protocol F (written before any run; 2026-12-10, after the second-round review). Post hoc; not externally registered.

## F1. MCC in every vehicle (deployment-faithful MCC-HybLoc)
In test set E, the neighbours' broadcast local filters were UKF+G even for MCC-HybLoc. F1 re-runs the ego-outage conditions of test set E on the same seeds (paired) with the neighbours' local filters set to MCC-UKF (nb_kind = "MCC"), for HybLoc and MCC-HybLoc: E1_all_egoout, E1_metal_egoout, E3_all_egoout, E3_metal_egoout (50 runs each), E2_egoout (100 runs).
Reported: mean/median p95, runs > 1 m and > 5 m, median ANEES; paired difference (MCC neighbours minus UKF+G neighbours) for MCC-HybLoc with bootstrap CI and two-sided Wilcoxon (Holm over 5).

## F2. Bias-magnitude sweep (decision map)
Synthetic errors as in the core simulator, nominal geometry, no outage, with the mean NLOS bias b in {0.05, 0.1, 0.2, 0.4, 0.8} m crossed with p_NLOS in {0.15, 0.30}; 30 runs per cell; seeds 8,000,000 + 10,000*i + r. Methods: UKF+G, MCC-UKF, HybLoc, MCC-HybLoc. Reported per cell: mean and median p95, runs > 1 m and > 5 m, median ANEES; the cell-wise winner by mean and by median. No hypothesis test; descriptive map.

No parameter is tuned. Results are reported whatever they show.

Note: one smoke-test run (F1, E2_egoout, run 0) was executed to check the runner before the full run; its checkpoint was deleted and it is re-run identically within the full run.
Code hashes: 80c86579cd53c124 hybloc_v3.py; afa81d901bf1b615 run_F.py; 
