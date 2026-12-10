# Pre-registration of the post hoc additions (written before any of these runs; 2026-12-10)

All settings below are fixed before running. No parameter of any estimator is retuned. Results are reported whatever they show.

## 1. Reproduction of published results
Re-run tune_v3.py, run_v3.py, run_net.py, run_stress.py from an empty work folder (CS_WORKDIR=/home/claude/repro_wd) with the current code; compare every column of per_run_metrics.csv, network_per_run.csv and stress_per_run.csv (excluding run-time columns) with the published files. Criterion: exact equality to 1e-9; any difference is reported and explained. Code hash and library versions are recorded.

## 2. Test set D — empirical range errors (anchor-only check on non-vehicular data; NOT validation)
Source: UTIL UWB TDOA identification dataset (Zhao et al.), static LOS tests (24 positions + one LOS file in the NLOS folder) and anchor–tag NLOS tests (6 materials x 6 positions). Error of a TDOA sample = tdoa12 - (|tag-an2| - |tag-an1|) (sign convention confirmed on LOS data before any filter run).
- LOS noise pool: all LOS TDOA errors, median removed (raw median 0.029 m reported), scaled by 1/sqrt(2) as a per-link proxy because a TDOA error combines two links. No trimming.
- NLOS bias pool: for anchor–tag NLOS files the obstructed link is an1–tag, so bias = -(error - LOS median). No trimming; negative values kept.
- In the simulator, the Markov LOS/NLOS state process, p_NLOS and dwell time are unchanged; at every epoch each range gets an independent draw from the LOS pool; on entering NLOS an episode bias is drawn from the NLOS pool (material chosen uniformly, then a sample uniformly) and held for the episode, plus the per-epoch LOS draw.
- Conditions: (a) "all materials", (b) "metal only" (closest to vehicle bodies), each in nominal (p_NLOS 0.15), heavy (0.30) and ego outage (0.15). V2V errors stay synthetic.
- Seeds 5,000,000 + 10,000*i + r, r < 50. Methods: EKF, UKF, MCC-UKF, UKF+G, CI-accept, HybLoc (filters keep sigma_UWB = 0.10 m).
- Primary comparison: HybLoc vs each method, paired Wilcoxon with Holm correction on per-run p95; also median p95, median ANEES, runs with max error > 1 m and > 5 m.

## 3. Centralized joint filter (idealized benchmark, not a competitor)
Same runs as the network experiment (seeds 3,000,000+, 3 scenarios x 50). One UKF over the stacked states of all four vehicles (20 states), with the same process noise, anchor noise, gate (6.635) and re-acquisition rule per vehicle. Information set: all anchor ranges of all vehicles and the raw V2V range of every pair within 20 m at every epoch, each pair used once with variance sigma_V2V^2 / 2 (the simulator averages the two directions); no beacon loss or latency. No tuning. Metrics: per-vehicle position error and position NEES (2-D), ego p95, ego and all-vehicle ANEES, runs > 1 m / > 5 m; paired bootstrap CI of the ego-p95 difference HybLoc - centralized.

## 4. Posterior Cramer-Rao bound
Recursive bound (Tichavsky et al.) evaluated along the true trajectory of each run, for the ego vehicle without V2V. Process noise: the true generating odometry noise only (sigma_v = 0.05 m/s, sigma_w = 0.01 rad/s); gyro bias and scale factor are constant states; the padded terms sigma_pv, sigma_pw are excluded. Prior = init_state covariance. Measurement noise sigma_UWB^2 = 0.01 m^2 per available anchor range.
- (a) no-NLOS sweep runs (seeds 2,500,000 + r, r < 30): exact LOS model.
- (b) nominal core runs (seeds 2,000,000 + r, first 30): oracle bound using only the LOS ranges.
Compared with the RMSE over runs at each epoch (time-averaged over epochs 10..end) of EKF, UKF, UKF+G, MCC-UKF. An RMSE below the bound beyond Monte Carlo error indicates a bug.
