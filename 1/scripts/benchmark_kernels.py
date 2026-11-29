#!/usr/bin/env python3
"""Performance measurements of the graph kernels used in task 1.

For Erdos-Renyi networks with mean degree 4 and N = 10^3 ... 10^6 (and
scale-free static-model networks) the script times
    * the network generators,
    * connected components (BFS),
    * articulation points (one Tarjan DFS),
    * the complete GAPR decomposition,
    * the exact removal curve S(f), <s>(f) for all N removal steps (union-find),
    * the all-pairs average distance ("diameter", N <= 10^4 only)
and reports the time per node/link, which should be constant for the
linear-time algorithms.

    python scripts/benchmark_kernels.py
Outputs: results/perf_kernels.json, figures/perf_kernels.png
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from netrepro import generators as gen
from netrepro import kernels as K
from netrepro.graphio import csr
from netrepro.util import fig, res


def best(f, reps=3):
    t = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        t.append(time.perf_counter() - t0)
    return min(t), out


def main():
    rng = np.random.default_rng(1)
    # warm up the JIT
    s, d = gen.er_gnm(200, 400, rng)
    ip, ix = csr(200, s, d)
    al = np.ones(200, bool)
    K.connected_components(ip, ix, al), K.articulation_points(ip, ix, al), K.gapr(ip, ix)
    K.removal_curve(ip, ix, np.arange(200, dtype=np.int32)), K.sum_distances(ip, ix, al, np.arange(200, dtype=np.int32), 1)
    gen.static_model(200, 4.0, 3.0, rng), gen.barabasi_albert(200, 2, rng)

    sizes = [1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    rows = []
    for model in ("ER c=4", "SF lambda=3 c=4"):
        for n in sizes:
            m = 2 * n
            make = (lambda: gen.er_gnm(n, m, rng)) if model.startswith("ER") else (lambda: gen.static_model(n, 4.0, 3.0, rng))
            t_gen, (s, d) = best(make, 2)
            t_csr, (ip, ix) = best(lambda: csr(n, s, d))
            alive = np.ones(n, bool)
            t_cc, _ = best(lambda: K.connected_components(ip, ix, alive))
            t_ap, ap = best(lambda: K.articulation_points(ip, ix, alive))
            t_gapr, g = best(lambda: K.gapr(ip, ix), 2)
            order = rng.permutation(n).astype(np.int32)
            t_curve, _ = best(lambda: K.removal_curve(ip, ix, order))
            row = dict(model=model, n=n, links=m, t_generate=t_gen, t_csr=t_csr, t_components=t_cc, t_articulation=t_ap,
                       t_gapr=t_gapr, gapr_steps=int(len(g[0]) - 1), t_removal_curve=t_curve, n_ap=float(ap.mean()))
            if n <= 10_000:
                src = np.arange(n, dtype=np.int32)
                t_d, (tot, cnt) = best(lambda: K.sum_distances(ip, ix, alive, src, 1), 1)
                row.update(t_all_pairs=t_d, diameter=tot / cnt)
            rows.append(row)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    with open(res("perf_kernels.json"), "w") as f:
        json.dump(rows, f, indent=1)

    fig_, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    keys = [("t_generate", "generator"), ("t_components", "connected components (BFS)"),
            ("t_articulation", "articulation points (Tarjan DFS)"), ("t_removal_curve", "removal curve, all N steps (union-find)"),
            ("t_gapr", "complete GAPR decomposition")]
    for ax, model in zip(axes, ("ER c=4", "SF lambda=3 c=4")):
        rs = [r for r in rows if r["model"] == model]
        ns = np.array([r["n"] for r in rs])
        for key, lab in keys:
            ax.loglog(ns, [1e9 * r[key] / (r["n"] + r["links"]) for r in rs], "o-", ms=4, lw=1, label=lab)
        ax.set_xlabel("N")
        ax.set_ylabel("time per node + link (ns)")
        ax.set_title(f"{model}: kernels are linear (flat curves); GAPR needs T(c) passes")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig_.tight_layout()
    fig_.savefig(fig("perf_kernels.png"), dpi=150)
    print("wrote", fig("perf_kernels.png"))


if __name__ == "__main__":
    main()
