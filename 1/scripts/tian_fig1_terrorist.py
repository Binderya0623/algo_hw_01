#!/usr/bin/env python3
"""Tian et al. 2017, Fig. 1 - articulation points and the greedy articulation
points removal (GAPR) decomposition of the 9/11 terrorist network (Krebs)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from netrepro import kernels as K
from netrepro.graphio import csr, read_ns, simplify
from netrepro.layout import spring_layout
from netrepro.stats import fisher_exact_two_tailed
from netrepro.util import fig, res


def main():
    u, v, nodes = read_ns("terrorists_911", "terrorists_911")
    rows = [ln.split(",") for ln in nodes.splitlines() if ln and not ln.startswith("#")]
    names = [r[2] for r in rows]
    hijacker = np.array([int(r[3]) < 4 for r in rows])      # groups 0-3 = the four flights
    n, s, d, _ = simplify(u, v)
    indptr, indices = csr(n, s, d)

    n_ap, n_ap_gcc, gcc, layer = K.gapr(indptr, indices)
    T_total = len(n_ap) - 1
    T_gcc = int(np.max(np.flatnonzero(n_ap_gcc > 0))) + 1   # steps that peel the giant component
    labels, sizes = K.connected_components(indptr, indices, layer < 0)
    rgb = labels == np.argmax(sizes)
    a = int((rgb & hijacker).sum())
    b = int((~rgb & hijacker).sum())
    c = int((rgb & ~hijacker).sum())
    e = int((~rgb & ~hijacker).sum())
    pval = fisher_exact_two_tailed(a, b, c, e)

    # APTA for comparison (Supplementary Note 2)
    _, _, apta_rgb = K.apta(indptr, indices, 1)
    overlap = (rgb & apta_rgb).sum() / max(1, (rgb | apta_rgb).sum())

    out = dict(nodes=n, links=len(s), n_ap_per_step=n_ap.tolist(), n_ap_in_gcc_per_step=n_ap_gcc.tolist(),
               gcc_per_step=gcc.tolist(), steps_total=T_total, layers_of_giant_component=T_gcc,
               rgb_size=int(rgb.sum()), hijackers=int(hijacker.sum()), hijackers_in_rgb=a,
               fisher_two_tailed_p=pval, aps_step0=[names[i] for i in np.flatnonzero(layer == 0)],
               apta_rgb_size=int(apta_rgb.sum()), gapr_apta_jaccard=float(overlap))
    with open(res("tian_fig1_terrorist.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))

    # ----------------------------------------------------------------- figure
    pos = spring_layout(n, s, d, seed=3)
    layer_col = ["#f2d98b", "#8fb8de", "#9ad1a3", "#d9b3e6"]
    nstep = T_total
    fig_, axes = plt.subplots(1, nstep + 1, figsize=(3.6 * (nstep + 1), 3.9))
    for t, ax in enumerate(axes):
        # nodes removed before step t (layer < t), and what was cut off with them
        removed = (layer >= 0) & (layer < t)
        alive = ~removed
        ap_now = layer == t
        lab, sz = K.connected_components(indptr, indices, alive)
        big = lab == np.argmax(sz)
        for a_, b_ in zip(s, d):
            on = alive[a_] and alive[b_]
            ax.plot(pos[[a_, b_], 0], pos[[a_, b_], 1], "-", lw=0.6 if on else 0.4,
                    color="0.25" if on else "0.88", zorder=1)
        for tt in range(t):
            m = layer == tt
            ax.scatter(pos[m, 0], pos[m, 1], s=22, color=layer_col[tt % 4], edgecolor="none", zorder=2)
        m = alive & ~ap_now
        if t == nstep:
            ax.scatter(pos[m & big, 0], pos[m & big, 1], s=150, color="#f3c6e8", edgecolor="none", zorder=1.5)
        ax.scatter(pos[m, 0], pos[m, 1], s=26, color="k", zorder=3)
        ax.scatter(pos[ap_now, 0], pos[ap_now, 1], s=44, color="#e8452c", zorder=4)
        if t == nstep:
            hj = hijacker & big
            ax.scatter(pos[hj, 0], pos[hj, 1], s=90, marker="s", facecolor="none", edgecolor="#d81b60", lw=1.3, zorder=5)
            hj = hijacker & ~big
            ax.scatter(pos[hj, 0], pos[hj, 1], s=90, marker="s", facecolor="none", edgecolor="0.45", lw=1.0, zorder=5)
        title = f"Step-{t}: {int(n_ap[t])} APs, GCC = {int(gcc[t])}"
        if t == nstep:
            title = f"Step-{t}: no AP left, RGB = {int(rgb.sum())} nodes"
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig_.suptitle("Greedy articulation points removal on the 9/11 terrorist network "
                  f"({n} nodes, {len(s)} links): red = articulation points, pale = peeled layers, "
                  f"squares = hijackers ({a} of {int(hijacker.sum())} in the RGB, Fisher P = {pval:.2e})", fontsize=10)
    fig_.tight_layout()
    fig_.savefig(fig("tian_fig1_terrorist_gapr.png"), dpi=170)
    print("wrote", fig("tian_fig1_terrorist_gapr.png"))


if __name__ == "__main__":
    main()
