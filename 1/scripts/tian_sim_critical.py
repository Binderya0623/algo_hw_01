#!/usr/bin/env python3
"""Tian et al. 2017, inset of Fig. 5a - distribution of the relative size of the
residual giant bicomponent of Erdos-Renyi networks exactly at the critical
mean degree c* = 3.39807..., obtained from many independent networks.

    python scripts/tian_sim_critical.py --n 1000000 --samples 2000 --workers 6
Output: results/tian_critical_N{N}.npz  (n_rgb and T of every sample)
"""
import argparse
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
from netrepro import theory as th
from netrepro.graphio import csr


def run_one(task):
    n, c, i = task
    rng = np.random.default_rng([406378, n, i])
    s, d = gen.er_gnm(n, int(round(c * n / 2)), rng)
    indptr, indices = csr(n, s, d)
    n_ap, _, gcc, _ = K.gapr(indptr, indices)
    return i, gcc[-1] / n, len(n_ap) - 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    cstar = th.bisect(lambda c: th.has_rgb(th.Poisson(c)), 3.0, 4.0, 1e-9)
    out = res(f"tian_critical_N{args.n}.npz")
    nrgb = np.full(args.samples, np.nan)
    T = np.zeros(args.samples, np.int64)
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        tasks = [(args.n, cstar, i) for i in range(args.samples)]
        for k, (i, r, tt) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            nrgb[i], T[i] = r, tt
            if (k + 1) % 100 == 0 or k + 1 == args.samples:
                done = ~np.isnan(nrgb)
                np.savez_compressed(out + ".tmp.npz", n=args.n, c=cstar, n_rgb=nrgb[done], T=T[done])
                os.replace(out + ".tmp.npz", out)
                print(f"{k + 1}/{args.samples} samples, {time.time() - t0:.0f} s", flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
