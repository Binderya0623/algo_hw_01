#!/usr/bin/env python3
"""Tian et al. 2017 - Monte-Carlo simulation of the greedy articulation-point
removal (GAPR) process on model networks (data for Figs 3b and 5a).

For Erdos-Renyi networks and static-model scale-free networks (lambda = 4, 3,
2.5) of size N, and a grid of mean degrees c, generate independent network
realisations, run the full GAPR process and record
    n_AP(t), n_GCC(t) for t = 0..TREC,   the number of steps T,   n_RGB.
Output: results/tian_models_N{N}.npz  (means and standard errors).

    python scripts/tian_sim_models.py --n 1000000 --reps 128 --workers 20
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

TREC = 10
KINDS = [("ER", None), ("SF4.0", 4.0), ("SF3.0", 3.0), ("SF2.5", 2.5)]


def c_grid(kind_idx, cstar):
    """Mean degrees: regular grid plus extra points around the RGB threshold c*."""
    tail = np.arange(10.5, 15.01, 0.5) if cstar > 8 else np.arange(11.0, 15.01, 1.0)
    base = np.concatenate([np.arange(0.25, 10.01, 0.25), tail])
    extra = cstar + np.array([-0.6, -0.3, -0.15, -0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6])
    g = np.unique(np.round(np.concatenate([base, extra]), 5))
    return g[g > 0]


def run_one(task):
    kind_idx, ci, c, rep, n = task
    lam = KINDS[kind_idx][1]
    rng = np.random.default_rng([20170131, kind_idx, int(round(c * 1e5)), rep, n])
    if lam is None:
        s, d = gen.er_gnm(n, int(round(c * n / 2)), rng)
    else:
        s, d = gen.static_model(n, c, lam, rng)
    indptr, indices = csr(n, s, d)
    del s, d
    n_ap, n_apg, gcc, _ = K.gapr(indptr, indices)
    T = len(n_ap) - 1
    ap = np.full(TREC + 1, 0.0)
    gc = np.full(TREC + 1, gcc[-1] / n)
    k = min(T, TREC) + 1
    ap[:k] = n_ap[:k] / n
    gc[:k] = gcc[:k] / n
    return kind_idx, ci, rep, ap, gc, T, gcc[-1] / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--reps", type=int, default=128)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or res(f"tian_models_N{args.n}.npz")

    cstars = [th.bisect(lambda c: th.has_rgb(th.Poisson(c)), 2.0, 5.0, 1e-6)]
    for _, lam in KINDS[1:]:
        cstars.append(th.bisect(lambda c: th.has_rgb(th.StaticSF(c, lam), tol=1e-12), 2.0, 40.0, 1e-5))
    print("theoretical RGB thresholds c*:", dict(zip([k for k, _ in KINDS], np.round(cstars, 5))), flush=True)
    grids = [c_grid(i, cs) for i, cs in enumerate(cstars)]

    shape = lambda g: (len(g), args.reps)
    AP = [np.zeros(shape(g) + (TREC + 1,)) for g in grids]
    GC = [np.zeros(shape(g) + (TREC + 1,)) for g in grids]
    TT = [np.zeros(shape(g)) for g in grids]
    RGB = [np.zeros(shape(g)) for g in grids]

    def save(done):
        out_d = dict(n=args.n, reps=done, kinds=np.array([k for k, _ in KINDS]), cstar=np.array(cstars))
        for ki, (name, _) in enumerate(KINDS):
            out_d[f"{name}_c"] = grids[ki]
            out_d[f"{name}_nap_t"] = AP[ki][:, :done]        # (c, rep, t)
            out_d[f"{name}_ngcc_t"] = GC[ki][:, :done]
            out_d[f"{name}_T"] = TT[ki][:, :done]
            out_d[f"{name}_nrgb"] = RGB[ki][:, :done]
        np.savez_compressed(out + ".tmp.npz", **out_d)
        os.replace(out + ".tmp.npz", out)

    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        # realisations are processed in batches; the file on disk always holds
        # a complete data set for the realisations finished so far
        for r0 in range(0, args.reps, args.batch):
            r1 = min(args.reps, r0 + args.batch)
            tasks = [(ki, ci, float(c), rep, args.n)
                     for ki, g in enumerate(grids) for ci, c in enumerate(g) for rep in range(r0, r1)]
            tasks.sort(key=lambda t: -t[2])      # heavy (large c) tasks first
            for ki, ci, rep, ap, gc, T, rgb in pool.imap_unordered(run_one, tasks, chunksize=1):
                AP[ki][ci, rep], GC[ki][ci, rep], TT[ki][ci, rep], RGB[ki][ci, rep] = ap, gc, T, rgb
            save(r1)
            print(f"{r1}/{args.reps} realisations of every (model, c) done, {time.time() - t0:.0f} s", flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
