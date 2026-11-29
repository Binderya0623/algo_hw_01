#!/usr/bin/env python3
"""Albert, Jeong & Barabasi 2000 - error and attack tolerance of the two model
networks (data for Figs 1, 2a, 3a, 3b and 4).

Networks: exponential (Erdos-Renyi, G(N, L)) and scale-free (Barabasi-Albert,
m = 2), both with N nodes and ~2N links (<k> = 4).
Node removal modes:
    failure   nodes removed in random order
    attack    nodes removed in decreasing order of their (initial) degree
    attack_r  like attack, but the degrees are recalculated after every removal
Measured as a function of the removed fraction f:
    d     "diameter" = average shortest-path length over all connected pairs
    S     relative size of the largest cluster
    <s>   average size of all other (isolated) clusters
and, for the scale-free network, the cluster-size distribution at selected f.

    python scripts/albert_models.py --workers 20
Output: results/albert_models.npz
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
from netrepro.graphio import csr

MODELS = ("E", "SF")
MODES = ("failure", "attack", "attack_r")
F_DIAM = np.round(np.arange(0.0, 0.0501, 0.002), 4)
F_DIST = (0.05, 0.18, 0.45)
NFRAG = 1000                      # resolution of the fragmentation curves


def make_network(model, n, rng):
    if model == "E":
        return gen.er_gnm(n, 2 * n, rng)
    return gen.barabasi_albert(n, 2, rng)


def removal_order(mode, indptr, indices, rng):
    n = len(indptr) - 1
    if mode == "failure":
        return rng.permutation(n).astype(np.int32)
    if mode == "attack":
        deg = np.diff(indptr)
        # decreasing initial degree, ties in random order
        return np.lexsort((rng.random(n), -deg)).astype(np.int32)
    return K.adaptive_degree_order(indptr, indices, n, int(rng.integers(0, 2**31 - 1)))


def run_one(task):
    model, mode, n, rep, want_diam = task
    rng_net = np.random.default_rng([2000, MODELS.index(model), n, rep])
    s, d = make_network(model, n, rng_net)
    indptr, indices = csr(n, s, d)
    rng = np.random.default_rng([406, MODELS.index(model), MODES.index(mode), n, rep])
    order = removal_order(mode, indptr, indices, rng)
    # --- fragmentation: exact curve for every number of removed nodes ---
    largest, ncomp, nalive = K.removal_curve(indptr, indices, order)
    idx = np.round(np.linspace(0, n, NFRAG + 1)).astype(np.int64)
    S = largest[idx] / n
    with np.errstate(divide="ignore", invalid="ignore"):
        s_avg = np.where(ncomp[idx] > 1, (nalive[idx] - largest[idx]) / np.maximum(ncomp[idx] - 1, 1), np.nan)
    # --- diameter ---
    diam = np.full(len(F_DIAM), np.nan)
    if want_diam:
        alive = np.ones(n, np.bool_)
        done = 0
        src = np.arange(n, dtype=np.int32)
        for j, f in enumerate(F_DIAM):
            k = int(round(f * n))
            alive[order[done:k]] = False
            done = k
            tot, cnt = K.sum_distances(indptr, indices, alive, src, 1)
            diam[j] = tot / cnt
    # --- cluster size distributions ---
    dists = []
    for f in F_DIST:
        alive = np.ones(n, np.bool_)
        alive[order[: int(round(f * n))]] = False
        _, sizes = K.connected_components(indptr, indices, alive)
        dists.append(np.bincount(sizes, minlength=n + 1))
    return model, mode, n, rep, S, s_avg, diam, dists, 2.0 * len(s) / n


def fig1_statistic(nrep=2000, n=130, links=215, seed=1):
    """Fraction of nodes that are first neighbours of the five most connected
    nodes in exponential and scale-free networks with 130 nodes and 215 links."""
    rng = np.random.default_rng(seed)
    out = {"E": [], "SF": []}
    for _ in range(nrep):
        for model in ("E", "SF"):
            s, d = gen.er_gnm(n, links, rng) if model == "E" else gen.ba_exact_links(n, links, rng)
            deg = np.bincount(np.r_[s, d], minlength=n)
            top = np.lexsort((rng.random(n), -deg))[:5]
            reached = np.zeros(n, bool)
            for a, b in zip(s, d):
                if a in top:
                    reached[b] = True
                if b in top:
                    reached[a] = True
            reached[top] = False
            out[model].append(reached.sum() / n)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--sizes", default="1000,5000,20000", help="extra system sizes (finite-size check)")
    p.add_argument("--size-reps", type=int, default=10)
    p.add_argument("--out", default=res("albert_models.npz"))
    args = p.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x]
    tasks = [(m, mode, args.n, r, True) for m in MODELS for mode in MODES for r in range(args.reps)]
    tasks += [(m, mode, n, r, mode != "attack_r") for n in sizes for m in MODELS for mode in MODES
              for r in range(args.size_reps)]
    tasks.sort(key=lambda t: -t[2])
    acc = {}
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for k, (model, mode, n, rep, S, s_avg, diam, dists, kmean) in enumerate(
                pool.imap_unordered(run_one, tasks, chunksize=1)):
            a = acc.setdefault((model, mode, n), dict(S=[], s=[], d=[], dist=[np.zeros(n + 1) for _ in F_DIST], k=[]))
            a["S"].append(S)
            a["s"].append(s_avg)
            a["d"].append(diam)
            a["k"].append(kmean)
            for i, h in enumerate(dists):
                a["dist"][i] += h
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                print(f"{k + 1}/{len(tasks)} runs, {time.time() - t0:.0f} s", flush=True)
    save = dict(f_diam=F_DIAM, f_dist=np.array(F_DIST), n_main=args.n, sizes=np.array(sizes),
                f_frag=np.linspace(0, 1, NFRAG + 1))
    for (model, mode, n), a in acc.items():
        key = f"{model}_{mode}_{n}"
        save[key + "_S"] = np.array(a["S"])           # (reps, f)
        save[key + "_s"] = np.array(a["s"])
        save[key + "_d"] = np.array(a["d"])
        save[key + "_kmean"] = np.array(a["k"])
        if n == args.n:
            # cluster-size histograms summed over realisations: rows = f values, columns = cluster size
            hist = np.array(a["dist"])
            smax = np.flatnonzero(hist.sum(0))[-1]
            save[key + "_hist"] = hist[:, : smax + 1]
            save[key + "_hist_reps"] = len(a["S"])
    st = fig1_statistic()
    save["fig1_reached_E"] = np.array(st["E"])
    save["fig1_reached_SF"] = np.array(st["SF"])
    np.savez_compressed(args.out, **save)
    print("fraction reached by the 5 most connected nodes (mean, std): ", st)
    print("saved", args.out)


if __name__ == "__main__":
    main()
