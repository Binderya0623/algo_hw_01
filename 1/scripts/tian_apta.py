#!/usr/bin/env python3
"""Tian et al. 2017 - articulation-point-targeted attack (APTA, first Results
section and Supplementary Notes 1-2).

APTA iteratively removes the most destructive articulation point, i.e. the AP
whose removal disconnects the largest number of nodes from the giant
component.  It is compared with the adaptive high-degree attack (always remove
the node with the largest current degree) on model networks and on a few real
networks, and the residual giant bicomponents of APTA and GAPR are compared
(Jaccard overlap).  The collective-influence attack of the supplement is not
implemented.

    python scripts/tian_apta.py [--n 20000 --reps 16]
Outputs: results/tian_apta.json, figures/tian_apta.png
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from netrepro import generators as gen
from netrepro import kernels as K
from netrepro.datasets import REAL_NETWORKS, load
from netrepro.graphio import csr
from netrepro.util import fig, res

QGRID = np.linspace(0, 0.4, 201)


def curves(n, s, d, seed):
    """n_GCC(q) for APTA and for the adaptive degree attack, RGB sizes and overlap."""
    indptr, indices = csr(n, s, d)
    order, gcc, apta_rgb = K.apta(indptr, indices, seed)
    q_apta = np.arange(len(gcc)) / n
    deg_order = K.adaptive_degree_order(indptr, indices, int(0.45 * n), seed)
    largest, _, _ = K.removal_curve(indptr, indices, deg_order)
    q_deg = np.arange(len(largest)) / n
    # APTA stops when the giant component is biconnected: its curve stays flat afterwards
    y_apta = np.interp(QGRID, q_apta, gcc / n, right=gcc[-1] / n)
    y_deg = np.interp(QGRID, q_deg, largest / n)
    _, _, _, layer = K.gapr(indptr, indices)
    labels, sizes = K.connected_components(indptr, indices, layer < 0)
    gapr_rgb = labels == np.argmax(sizes)
    if sizes.max() <= 2:
        gapr_rgb[:] = False
    if apta_rgb.sum() <= 2:
        apta_rgb = np.zeros(n, bool)
    union = (gapr_rgb | apta_rgb).sum()
    jac = (gapr_rgb & apta_rgb).sum() / union if union else float("nan")
    return y_apta, y_deg, len(order) / n, gapr_rgb.mean(), apta_rgb.mean(), jac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--reps", type=int, default=16)
    args = p.parse_args()
    rng = np.random.default_rng(99)
    cases = [("Erdős–Rényi, c = 2.5", lambda: gen.er_gnm(args.n, int(2.5 * args.n / 2), rng)),
             ("Erdős–Rényi, c = 4", lambda: gen.er_gnm(args.n, 2 * args.n, rng)),
             ("Scale-free λ = 3, c = 4", lambda: gen.static_model(args.n, 4.0, 3.0, rng)),
             ("Scale-free λ = 3, c = 7", lambda: gen.static_model(args.n, 7.0, 3.0, rng))]
    real = ["PG-WestState", "openflights", "as20000102", "p2p-Gnutella08"]
    fig_, axes = plt.subplots(2, 4, figsize=(18, 8))
    out = {}
    for ax, (name, make) in zip(axes[0], cases):
        ya, yd, stop, rg, ra, jac = [], [], [], [], [], []
        for r in range(args.reps):
            s, d = make()
            a, b, c, g1, g2, j = curves(args.n, s, d, 100 + r)
            ya.append(a), yd.append(b), stop.append(c), rg.append(g1), ra.append(g2), jac.append(j)
        ya, yd = np.mean(ya, 0), np.mean(yd, 0)
        ax.plot(QGRID, ya, color="#e4572e", lw=1.8, label="APTA (most destructive articulation point)")
        ax.plot(QGRID, yd, color="#2a7fd4", lw=1.5, label="adaptive high-degree attack")
        ax.axvline(np.mean(stop), color="#e4572e", ls=":", lw=1)
        ax.set_title(f"{name}  (N = {args.n:,}, {args.reps} networks)")
        better = QGRID[(ya < yd - 1e-9)]
        out[name] = dict(apta_stops_at_q=float(np.mean(stop)), rgb_gapr=float(np.mean(rg)), rgb_apta=float(np.mean(ra)),
                         jaccard_gapr_apta=float(np.nanmean(jac)) if not np.all(np.isnan(jac)) else None,
                         apta_better_up_to_q=float(better.max()) if len(better) else 0.0,
                         gcc_at_q0p05=dict(apta=float(np.interp(0.05, QGRID, ya)), degree=float(np.interp(0.05, QGRID, yd))),
                         gcc_at_q0p10=dict(apta=float(np.interp(0.10, QGRID, ya)), degree=float(np.interp(0.10, QGRID, yd))))
    for ax, name in zip(axes[1], real):
        entry = [e for e in REAL_NETWORKS if e[1] == name][0]
        n, s, d = load(entry)
        ya, yd, stop, rg, ra, jac = curves(n, s, d, 5)
        ax.plot(QGRID, ya, color="#e4572e", lw=1.8, label="APTA")
        ax.plot(QGRID, yd, color="#2a7fd4", lw=1.5, label="adaptive high-degree attack")
        ax.axvline(stop, color="#e4572e", ls=":", lw=1)
        ax.set_title(f"{name}  (N = {n:,}, L = {len(s):,})")
        better = QGRID[(ya < yd - 1e-9)]
        out[name] = dict(apta_stops_at_q=float(stop), rgb_gapr=float(rg), rgb_apta=float(ra),
                         jaccard_gapr_apta=None if np.isnan(jac) else float(jac),
                         apta_better_up_to_q=float(better.max()) if len(better) else 0.0,
                         gcc_at_q0p05=dict(apta=float(np.interp(0.05, QGRID, ya)), degree=float(np.interp(0.05, QGRID, yd))),
                         gcc_at_q0p10=dict(apta=float(np.interp(0.10, QGRID, ya)), degree=float(np.interp(0.10, QGRID, yd))))
    for ax in axes.ravel():
        ax.set_xlim(0, 0.4)
        ax.set_ylim(0, 1)
        ax.set_xlabel("q (fraction of removed nodes)")
        ax.set_ylabel(r"$n_{GCC}$")
    axes[0, 0].legend(fontsize=8)
    fig_.suptitle("Articulation-point-targeted attack versus adaptive degree attack (dotted line: APTA stops, "
                  "the giant component has become biconnected or is destroyed)")
    fig_.tight_layout()
    fig_.savefig(fig("tian_apta.png"), dpi=150)
    with open(res("tian_apta.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
