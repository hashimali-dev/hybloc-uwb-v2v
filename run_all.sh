#!/usr/bin/env bash
# Re-runs every experiment of the paper, then rebuilds tables and figures and compares with the published results.
# Takes several hours on 2 CPU cores (about 1 h on 8). Set HYBLOC_WORK to put checkpoints elsewhere.
# Test set D needs the UTIL data pools first (see README, step 2); without them, steps for test set D are skipped.
set -euo pipefail
cd "$(dirname "$0")"
python tune_v3.py
python run_v3.py
python run_net.py
python run_stress.py
if [ -f "${HYBLOC_POOLS:-data_util/pools}/los_tdoa_err.npy" ]; then
  python run_ext.py
  python run_ext2.py
  [ -f "${HYBLOC_POOLS:-data_util/pools}/seq_pools.npz" ] && python run_E.py && python analyse_E.py && python run_F.py && python analyse_F.py
  python run_G.py && python analyse_G.py design && python run_G.py --test SF && python analyse_G.py test SF
  python run_G3.py && python analyse_G3.py
  # Protocol L (prereg_L.md): needs internet access to data.uni-hannover.de (LUCOOP, CC BY-NC 3.0; not redistributed)
  if python fetch_lucoop.py; then
    python analyse_L1.py data_lucoop/x results/L1 && python run_L.py results/L1/L_v2v_pools.npz \
      && python analyse_L.py "${HYBLOC_WORK:-work}/.cache/L_rows.json" results/L2 && python run_L_post.py results/L1/L_v2v_pools.npz
  else
    echo "LUCOOP download failed: skipping protocol L"
  fi
else
  echo "UTIL pools not found: skipping test set D, centralized reference and PCRLB (run_ext.py, run_ext2.py)"
fi
python analyse_v3.py
python analyse_stress.py
[ -f work/.cache/ext_rows.json ] && python analyse_ext.py || true
python compare_repro.py
