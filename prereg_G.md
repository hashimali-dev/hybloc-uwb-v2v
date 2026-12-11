# Internal protocol G (written before any design or test run; 2026-12-11, 10:30 UTC+3). Not externally registered.

## Aim
Remove the rare failure of the MCC filters under large NLOS biases without losing their accuracy with measured errors, and add a cooperative (network) posterior Cramér–Rao bound.

## G0. Candidate safeguards (defined before any run)
- MCC-S: the kernel weights of the range residuals are computed on residuals whitened by the innovation standard deviation sqrt(diag(H P H^T + R)) instead of sqrt(R) (hypothesised cause: with an uncertain prior, R-whitening makes every range look like an outlier, so the filter stops correcting).
- MCC-F: unchanged MCC update plus a fallback: if the largest range weight stays below 0.1 for N_r = 10 epochs, the position covariance is inflated by 4 m^2 and a standard UKF update with all ranges is applied (the same constants as HybLoc's re-acquisition rule).
- MCC-SF: both.
Kernel width stays 1.0; the constants 0.1, 10 and 4 m^2 are fixed here and not tuned.

## G1. Design phase (selection; results reported but not used as evidence)
Seeds 9,000,000 + 10,000*i + r, 50 runs per condition: synthetic heavy NLOS (p 0.30, bias 0.6 m), synthetic bias 0.8 m (p 0.15), synthetic nominal, measured metal nominal (i.i.d.), measured all heavy (i.i.d.). Methods: MCC-UKF, MCC-S, MCC-F, MCC-SF (non-cooperative).
Selection rule, fixed now: the candidate with the fewest runs above 5 m summed over the three synthetic conditions; ties broken by the fewest runs above 1 m, then by the lowest mean p95 averaged over the two measured conditions. If no candidate has fewer runs above 5 m than MCC-UKF, the safeguard is reported as unsuccessful and the test phase is still run with MCC-SF.

## G2. Test phase (evidence)
Seeds 9,500,000 + 10,000*i + r. Conditions: synthetic nominal, heavy (p 0.30), bias 0.8 m at p 0.15 and at p 0.30 (100 runs each); measured i.i.d. all and metal x nominal, heavy, ego outage (50 runs each). Methods: HybLoc, MCC-HybLoc, MCC-X-HybLoc (X = selected safeguard), MCC-UKF, MCC-X.
Hypotheses (paired two-sided tests, Holm within each family):
- H1 (failures): over the four synthetic conditions pooled (400 paired runs), MCC-X-HybLoc has fewer runs above 5 m than MCC-HybLoc (exact McNemar test on discordant runs).
- H2 (accuracy kept): in each of the four measured nominal and heavy conditions, the mean paired difference of p95 between MCC-X-HybLoc and MCC-HybLoc has a 95 % bootstrap upper bound below +5 mm (non-inferiority margin, fixed now).
- H3 (benefit over the gate): in the same four conditions, MCC-X-HybLoc is more accurate than HybLoc (Wilcoxon, Holm over 4).
Also reported: runs above 1 m and 5 m, mean and median p95, median ANEES for all methods and conditions, and whether MCC-X-HybLoc ever exceeds 5 m.

## G3. Network posterior Cramér–Rao bound
For the network experiment runs (seeds 3,000,000+, 3 scenarios x 50 runs; the first 30 runs of each are used), compute the recursive PCRLB of the stacked 20-state system (all four vehicles) along the truth with the true odometry noise, all available LOS anchor ranges (sigma_UWB^2) and all V2V pairs within 20 m (variance sigma_V2V^2/2, each pair once), and report sqrt(trace) of the ego position block averaged over epochs 10–1200 against the ego RMSE of no-V2V, naive, HybLoc and the centralized reference over the same runs and epochs. NLOS ranges are excluded from the bound (LOS-only bound). The per-run error histories needed are recomputed on the same seeds.

## Reporting
Everything above is reported whatever it shows; design-phase numbers are labelled as such.

Code hashes before the design run: f561cdd65251889c hybloc_v3.py; 8519cbb198686c7c run_G.py; 

Note (G3): a smoke test of pcrlb_network and run_central was run on network nominal run 29 (inside the evaluation subset) before the G3 run; it only checked that the code runs; run_G3.py recomputes it.
G3 code hashes: da06941c5341b463 hybloc_ext.py; ba292886cc9234da run_G3.py; 

## Amendments after the protocol review (made before any design or test result was seen; the first design run was stopped after 20 checkpoint files, which were discarded unread)
1. Selection eligibility: a candidate is eligible only if its mean p95 averaged over the two measured design conditions is at most MCC-UKF's + 5 mm. The selection rule is applied among eligible candidates; if none is eligible, this is reported and the rule is applied to all candidates.
2. H2 is an intersection-union test: all four conditions must have the upper end of the two-sided 95 % bootstrap CI (2000 resamples, seed 19) of the paired mean difference (MCC-X-HybLoc minus MCC-HybLoc) below +5 mm; no Holm correction.
3. H1: exact two-sided McNemar test on discordant runs (>5 m). With few expected failures, non-significance is reported as inconclusive. The exact (Clopper–Pearson) 95 % upper bound of MCC-X-HybLoc's failure rate over the 400 synthetic runs is also reported.
4. A method that raises an exception is recorded with its exception text, error 1000 m and failed = True; such runs count as failures (> 5 m) in H1, enter H2–H3 with their 1000 m error, and are listed. All methods were smoke-tested on non-protocol seeds (123, 124) before the run.
5. The number of fallback triggers per run is logged (MCC-F, MCC-SF and their HybLoc versions).
6. Checkpoints of the test phase are tagged with the selected safeguard.
7. Analysis scripts analyse_G.py and analyse_G3.py are written before the runs; hashes below.
8. G3 reports sqrt(mean over runs and epochs 10–1200 of the bound's trace) against the RMSE over the same runs and epochs; three bounds: LOS-only (NLOS ranges discarded; a genie reference, not a strict bound), all ranges with known biases (a lower genie bound), and without V2V (sanity check: equals the single-vehicle LOS-only bound to 1e-15). Bounds are evaluated along the truth, with the filters' initial covariance as prior.
Hashes (final, before any run): a115424424ac080a hybloc_v3.py; 3eebdba332652955 hybloc_ext.py; 6829b1fac35c05a9 run_G.py; 021b549c7cb09296 run_G3.py; 5779d1f5864b750e run_ext.py; c448b96f0e24d623 analyse_G.py; f50106f768156156 analyse_G3.py; 
