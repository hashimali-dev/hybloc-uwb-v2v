"""Geometric check that, in every UTIL anchor-tag NLOS test, the obstacle lies on the anchor-1-tag link.
Usage: python check_obstacles.py <identification-dataset folder>"""
import sys, glob, numpy as np


def pose(f):
    d = {}
    for line in open(f):
        x = line.strip().split(',')
        if len(x) >= 4:
            d[x[0]] = np.array(list(map(float, x[1:4])))
    return d


def seg_dist(a, b, p):
    a, b, p = a[:2], b[:2], p[:2]
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(a + t * (b - a) - p)


if __name__ == '__main__':
    r = []
    for f in sorted(glob.glob(sys.argv[1] + '/nlos/anTag/*/data*/*_pose.txt')):
        P = pose(f); c = np.mean([P[k] for k in P if k.startswith('obs')], 0)   # obstacle centroid
        r.append((seg_dist(P['an1_p'], P['tag_p'], c), seg_dist(P['an2_p'], P['tag_p'], c)))
    r = np.array(r)
    print(len(r), 'files; max distance to an1-tag line', r[:, 0].max().round(2), 'm; min distance to an2-tag line', r[:, 1].min().round(2), 'm')
