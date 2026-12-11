# Protocol L — real vehicular UWB ranges from the LUCOOP dataset

Written 2026-12-11, before any range residual was computed. Seen so far: file formats, the README files,
the count of valid ranges per unit pair (rover 205 only; 1874 V2V ranges to 105 and 104; 267 V2X ranges to
the static units 101, 106, 110; further ranges to units 102, 103, 107, 108 whose positions are not published).
No residual, no trajectory-to-range comparison and no plot of the ranges has been made.

Data: LUCOOP (Axmann et al., IEEE IV 2023; DOI 10.25835/75o9yrc0; CC BY-NC 3.0), files UWB/UWB.zip
(identical to the version in Updates.zip, which supersedes the file server), Trajectories (Vehicle3 from
Updates.zip), Transformations. Raw data are not redistributed; the scripts download and check them.

## L1 — Real vehicular range errors (descriptive, primary)

1. Range time: t = Start Time + deltaT(PC) of that range. Clock offset between the UWB log and the trajectories:
   candidates {0, -18, +18} s only (zero, or the GPS-UTC leap seconds of 2021 in either direction); the
   candidate with the smallest median absolute residual over all valid V2V and V2X ranges is used, and all
   three are reported. No continuous offset is fitted.
2. Truth: the ICP-based trajectories of all three vehicles (platform origin, UTM, normal height, roll/pitch/yaw,
   10 Hz), linearly interpolated (angles unwrapped); the UWB antenna is placed with the published UWB2Platform
   lever arm and the README's rotation matrix. Static units: published UTM coordinates. True range = 3D distance.
3. Truth check: vehicle 1's ICP trajectory with the Prism2Platform lever arm is compared with the total-station
   track (horizontal and 3D differences, median, RMS, 95th percentile). Reported as the truth uncertainty;
   if its RMS exceeds 0.10 m this is stated as a limitation of L1.
4. Exclusions (only these): range status not 0; units with unpublished positions (102, 103, 107, 108); ranges
   outside the time span of both trajectories involved; ranges where the nearest trajectory sample is more than
   0.2 s away. No outlier removal.
5. Residual e = measured - true. Reported separately for V2V and V2X and per unit pair: n, median, mean,
   SD, 1.4826*MAD, 5th/95th percentiles, 95th percentile of |e|, share of |e| > 0.3, 0.5 and 1 m, the lag-1
   autocorrelation; 95 % CIs by moving-block bootstrap over time (blocks of 10 consecutive ranges, 2000
   resamples, seed 23). Residual versus true distance is plotted.
6. Comparison with the simulation's assumptions, stated without a test: V2V sigma 0.15 m (zero bias, Gaussian);
   anchor sigma 0.10 m with exponential NLOS biases of mean 0.6 m.

## L2 — Network experiment with real V2V errors (test set L)

1. Pool: all V2V residuals of L1 (both pairs), as contiguous time-ordered sequences per pair (split at gaps > 3 s).
   The median bias is kept (it is part of the real error).
2. Primary variant L2-block: for each neighbor and run, a random sequence and start are drawn; residuals are held
   for 1 s (sample-and-hold at the 1 Hz logging rate) and the sequence wraps. Secondary variant L2-iid: each
   10 Hz V2V range draws an independent residual from the pool.
3. The V2V residual replaces the Gaussian V2V noise of the simulator; everything else is the core simulator with
   synthetic anchor errors (nominal p_NLOS 0.15). Filters keep their published settings (sigma_V2V 0.15 m); nothing
   is retuned.
4. Conditions: ego outage (50-80 s, ego only) and nominal, each with both variants; 100 runs per condition;
   seeds 10,000,000 + 10,000*i + r (i = condition index in the order ego-block, ego-iid, nominal-block, nominal-iid).
5. Methods: UKF+G, MCC-UKF, CI-accept, HybLoc, MCC-HybLoc (MCC-SF-HybLoc as secondary).
6. Hypotheses (L2-block, primary):
   - HL1: in the ego outage, HybLoc's mean 95th-percentile error is at most half of UKF+G's (ratio of means
     <= 0.5, with 95 % paired bootstrap CI of the ratio, 2000 resamples, seed 29; met if the upper CI end is
     below 0.5). This repeats the paper's main cooperative claim with real V2V errors.
   - HL2: in the ego outage, HybLoc's median ANEES is reported against the Gaussian-V2V value of test set B
     (descriptive; overconfidence is expected if real V2V errors are biased).
   - HL3: in the nominal condition, HybLoc is not worse than UKF+G by more than 5 mm (paired mean difference,
     upper 95 % bootstrap CI end below +5 mm).
   Both HL1 and HL3 are reported whatever their outcome; L2-iid and MCC variants are descriptive.
7. Runs above 1 m and 5 m are counted for every method.

## Reporting

A new subsection "Real vehicular UWB ranges (LUCOOP)" and a limitations update. L1 is described as an
error characterization from real vehicles in an urban street, not as a car-park validation; L2 is a simulation
with real V2V errors, not a field validation.

## Amendments after the protocol review (before any residual was computed)

1. Timing. Start Time is whole seconds; deltaT(PC) adds only the offset within the logging cycle, so up to about
   1 s of timing error can remain. Primary L1 statistics and the L2 pool use only ranges whose truth-only range
   rate |d(true range)/dt| is below 0.05 m/s; all-epoch statistics and the least-squares slope of the residual
   on the range rate are reported as diagnostics, without correction.
2. UTM scale. Horizontal distances are divided by the UTM point scale factor at the mean easting
   (k = 0.9996 (1 + x^2 / (2 R^2)), x = E - 500 km, R = 6,381 km).
3. Offset stop rule. If no candidate offset gives a median |residual| below 1 m, the data are reported as unusable
   and no further candidates are tried.
4. Truth. Besides the total-station check for vehicle 1, UWB-free checks for vehicle 2 (INS trajectory, which
   refers to the platform origin, against ICP) and vehicle 3 (MMS trajectory with the RIEGL2Platform transform,
   against ICP). The truth error of a pair is about sqrt(2) times the single-vehicle figure; residual SDs are
   upper bounds of the UWB error. The ICP trajectories are LiDAR-based per the dataset description; we did not
   verify independently that UWB was not used.
5. Exclusions. Status-0 ranges equal to 0.000 m are excluded. Quality fields (QR, Noise, Vpeak) are not used.
6. Pool range. The L2 pool is restricted to true ranges <= 20 m (the simulator's V2V range limit); all ranges
   as sensitivity.
7. HL1 is a weak replication (UKF+G dead-reckons for 30 s). The informative L2 outcome is the paired degradation
   of HybLoc with real versus Gaussian V2V errors on the same seeds: ratio of mean 95th-percentile errors with
   95 % paired bootstrap CI. Reading fixed in advance: upper CI end <= 1.25 "little degradation"; lower CI end
   >= 1.5 "substantial degradation"; otherwise "moderate". Gaussian-V2V runs on the same seeds are added
   (conditions ego-gauss, nominal-gauss).
8. Pool uncertainty. One drive, one rover, two pairs. Sensitivity: per-pair pools (105 only, 104 only), ego
   outage, block variant, 50 runs each. Run-bootstrap CIs do not include the uncertainty of the pool itself;
   this is stated.
9. Licence. The residual pool is derived from CC BY-NC data and is not redistributed; scripts regenerate it.

## Addition after L1 results were seen (exploratory, before any L2 run)
The primary pool (slow range rate, <= 20 m) holds only 47 residuals in 6 sequences, because few V2V epochs have a
range rate below 0.05 m/s. An exploratory condition X_ego_allepoch uses all V2V residuals <= 20 m (924 residuals,
45 sequences), which include the timing error of the 1 s log stamps and therefore overstate the UWB error. It is
reported as exploratory, beside, not instead of, the pre-specified conditions.

## Deviation in the truth check (recorded after L1, before any L2 result)
With the published Prism2Platform lever arm, vehicle 1's ICP track differs from the total station by about 1.0 m
(median horizontal). The README's Figure 2 places the prism ahead of the platform origin (+x), whereas the file
gives x = -0.55 m; the UWB unit in the same figure lies at +x, +y, as its file states. We therefore read the prism
file as sign-reversed; with the reversed lever arm the median horizontal difference is 0.118 m (RMS 0.177 m).
Both figures are reported. The UWB lever arms, and hence all L1 residuals, are unchanged. The truth RMS exceeds
0.10 m, so per item L1.3 this is stated as a limitation.

## Post hoc sensitivity analyses after internal review (recorded before they were run; exploratory)
The internal review of the L2 results found that block resampling wraps short sequences (5-19 values) over the
whole 120 s run, so a sequence's offset persists for the run and the one gross residual in the pool (-5.69 m,
in sequence main__005) recurs every few seconds on one link in six. Three exploratory analyses, ego outage,
seeds of ego_block (paired):
 S1 offset_only (100 runs): Gaussian V2V noise (sigma 0.15 m, the same draws as ego_gauss) plus a constant offset
    per link, drawn uniformly from the two measured slow-rate pair medians (-0.058 m, +0.093 m) after all other
    random draws, so anchor data and Gaussian noise equal those of ego_gauss.
 S2 no_gross (100 runs): block pool without sequence main__005.
 S3 leave-one-sequence-out (6 x 50 runs): block pool without each sequence in turn; the spread of HybLoc's
    degradation factor across the six is reported as the pool's own uncertainty.
Also reported: the least-squares slope of residual on range rate for |residual| < 1 m (robust diagnostic) and the
share of slow-rate V2V ranges taken while vehicle 1 moved slower than 0.3 m/s.
