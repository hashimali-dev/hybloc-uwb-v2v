"""Test set E: per-file error sequences (recorded order kept) from the UTIL identification dataset.
LOS: (TDOA error - global LOS median) / sqrt(2). NLOS (anchor-tag, obstructed link an1-tag):
-(TDOA error - global LOS median). Usage: python make_pools_seq.py <identification-dataset> <out folder>"""
import sys, os, glob, numpy as np
from make_pools import tdoa_err

if __name__ == '__main__':
    B, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    los_folders = sorted(glob.glob(B + '/los/*/*')) + [B + '/nlos/los-data']
    los = [tdoa_err(f) for f in los_folders]
    med = np.median(np.concatenate(los))
    arrays = {f'los_{i}': (e - med) / np.sqrt(2) for i, e in enumerate(los)}
    for m in sorted(os.listdir(B + '/nlos/anTag')):
        for j, f in enumerate(sorted(glob.glob(f'{B}/nlos/anTag/{m}/data*'))):
            arrays[f'nlos_{m}_{j}'] = -(tdoa_err(f) - med)
    np.savez(f'{out}/seq_pools.npz', **arrays)
    print(len(los), 'LOS files;', sum(k.startswith('nlos') for k in arrays), 'NLOS files; median', round(med, 4))
