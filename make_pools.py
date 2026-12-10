"""Derive the empirical UWB error pools of test set D from the UTIL identification dataset
(Zhao et al., IJRR 2024; https://utiasdsl.github.io/util-uwb-dataset/). The raw data are not
redistributed: download dataset.7z from the dataset's GitHub release and extract
dataset/identification-dataset, then run:  python make_pools.py <identification-dataset folder> <out folder>
Error of a TDOA sample = tdoa12 - (|tag-an2| - |tag-an1|); in the anchor-tag NLOS tests the
obstructed link is an1-tag, so NLOS bias = -(error - median LOS error). No trimming."""
import sys, os, glob, numpy as np, pandas as pd


def pose(f):
    d = {}
    for line in open(f):
        x = line.strip().split(',')
        if len(x) >= 4:
            d[x[0]] = np.array(list(map(float, x[1:4])))
    return d


def tdoa_err(folder):
    P = pose(glob.glob(folder + '/*_pose.txt')[0]); D = pd.read_csv(glob.glob(folder + '/*_data.csv')[0])
    d1 = np.linalg.norm(P['tag_p'] - P['an1_p']); d2 = np.linalg.norm(P['tag_p'] - P['an2_p'])
    return D['tdoa12'].dropna().values - (d2 - d1)


if __name__ == '__main__':
    B, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    los = np.concatenate([tdoa_err(f) for f in sorted(glob.glob(B + '/los/*/*')) + [B + '/nlos/los-data']])
    med = np.median(los)
    pools = {m: -(np.concatenate([tdoa_err(f) for f in sorted(glob.glob(f'{B}/nlos/anTag/{m}/data*'))]) - med)
             for m in sorted(os.listdir(B + '/nlos/anTag'))}
    np.save(f'{out}/los_tdoa_err.npy', los); np.savez(f'{out}/nlos_bias.npz', **pools)
    print('LOS n', los.size, 'median', round(med, 4), {m: round(float(np.median(v)), 3) for m, v in pools.items()})
