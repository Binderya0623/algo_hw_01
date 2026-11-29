#!/usr/bin/env python3
"""Tian et al. 2017, Fig. 2 - articulation points and the residual giant
bicomponent in real networks and in their randomised counterparts.

For every network of netrepro/datasets.py:
  * n_AP  = fraction of articulation points,
  * n_RGB = relative size of the residual giant bicomponent (full GAPR),
and the same two quantities averaged over R realisations (R = 100 for networks with
at most 10^5 links, 20 up to 10^6 links, 5 above) of
  * the Erdos-Renyi randomisation (same N and L, links placed at random),
  * the degree-preserving randomisation (double edge swaps).
Output: results/tian_real_networks.csv

    python scripts/tian_real_networks.py --reps 100 --workers 20
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from netrepro.util import limit_threads, res

limit_threads()
import multiprocessing as mp

import numpy as np

from netrepro import generators as gen
from netrepro import kernels as K
from netrepro.datasets import REAL_NETWORKS, load
from netrepro.graphio import csr
from netrepro.stats import mean_sem

_cache = {}


def get(idx):
    if idx not in _cache:
        _cache.clear()
        _cache[idx] = load(REAL_NETWORKS[idx])
    return _cache[idx]


def measure(n, s, d):
    indptr, indices = csr(n, s, d)
    n_ap, _, gcc, _ = K.gapr(indptr, indices)
    return n_ap[0] / n, gcc[-1] / n, len(n_ap) - 1


def run_one(task):
    idx, kind, rep = task
    n, s, d = get(idx)
    rng = np.random.default_rng([14223, idx, kind, rep])
    if kind == 0:
        s2, d2 = gen.er_gnm(n, len(s), rng)
    else:
        s2, d2 = gen.degree_preserving_randomization(n, s, d, rng, swaps_per_edge=10)
    return (idx, kind, rep) + measure(n, s2, d2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--only", default=None, help="comma separated network names (for testing)")
    p.add_argument("--out", default=res("tian_real_networks.csv"))
    args = p.parse_args()
    sel = [i for i, e in enumerate(REAL_NETWORKS) if args.only is None or e[1] in args.only.split(",")]
    t0 = time.time()
    real = {}
    for i in sel:
        n, s, d = load(REAL_NETWORKS[i])
        real[i] = (n, len(s)) + measure(n, s, d)
        print("%-22s %-16s N=%8d L=%8d  n_AP=%.4f  n_RGB=%.4f  T=%d" % (REAL_NETWORKS[i][:2] + real[i]), flush=True)
    # number of randomised counterparts per network: args.reps (100 in the paper) for
    # networks with up to 10^5 links, fewer for the very large ones (to bound the run time)
    def nrep(i):
        links = real[i][1]
        return args.reps if links <= 100_000 else max(1, args.reps // 5) if links <= 1_000_000 else max(1, args.reps // 20)

    tasks = [(i, kind, rep) for i in sel for kind in (0, 1) for rep in range(nrep(i))]
    tasks.sort(key=lambda t: -real[t[0]][1])          # largest networks first
    acc = {(i, k): np.full((nrep(i), 2), np.nan) for i in sel for k in (0, 1)}
    with mp.Pool(args.workers) as pool:
        for j, (i, kind, rep, nap, nrgb, _) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            acc[(i, kind)][rep] = (nap, nrgb)
            if (j + 1) % 100 == 0 or j + 1 == len(tasks):
                print(f"{j + 1}/{len(tasks)} randomisations, {time.time() - t0:.0f} s", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("category name N L n_ap n_rgb T reps n_ap_er n_ap_er_sem n_rgb_er n_rgb_er_sem "
                   "n_ap_deg n_ap_deg_sem n_rgb_deg n_rgb_deg_sem".split())
        for i in sel:
            row = list(REAL_NETWORKS[i][:2]) + [real[i][0], real[i][1], "%.6f" % real[i][2], "%.6f" % real[i][3],
                                                 real[i][4], nrep(i)]
            for kind in (0, 1):
                for col in (0, 1):
                    m, se = mean_sem(acc[(i, kind)][:, col])
                    row += ["%.6f" % m, "%.6f" % se]
            w.writerow(row)
    print("saved", args.out)


if __name__ == "__main__":
    main()
