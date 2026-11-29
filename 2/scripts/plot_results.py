#!/usr/bin/env python3
"""Figures and summary tables for the Lipton-Tarjan reproduction.

Reads the CSV files written by build/lt_bench (see run_all.sh) from results/
and writes figures/*.png and results/summary.json.
"""
import csv
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
BOUND = 2 * math.sqrt(2)
HALF_BOUND = BOUND / (1 - math.sqrt(2 / 3))
COL = dict(A="#3b7dd8", B="#f2a33a", C="#d62728")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if ("." in v or "e" in v) else int(v)
            except ValueError:
                pass
    return rows


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def family_style(families):
    cmap = plt.get_cmap("tab10")
    marks = "osD^vP*Xh"
    return {f: dict(color=cmap(i % 10), marker=marks[i % len(marks)]) for i, f in enumerate(families)}


SUMMARY = {}


# ----------------------------------------------------------------------------- examples
def fig_examples():
    names = [("grid_corner", "40 x 40 grid, BFS root in a corner"), ("grid_centre", "40 x 40 grid, root in the centre"),
             ("polar", "polar grid (14 rings x 84), root = centre"), ("hex", "hexagonal lattice, root in a corner"),
             ("delaunay", "Delaunay triangulation (2500 points), root = leftmost point"),
             ("delaunay_centre", "the same triangulation, central root"),
             ("delaunay_thin", "Delaunay with 40% of the edges removed"),
             ("delaunay_half", "Corollary 3: both parts <= n/2 (repeated separation)")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.8))
    info = {}
    for ax, (name, title) in zip(axes.ravel(), names):
        path = os.path.join(RES, "examples", name + ".txt")
        with open(path) as f:
            f.readline()
            n, m, root, case, l0, l1, l2, sa, sb, sc = map(int, f.readline().split())
            lines = f.read().split("\n")
        data = np.array([ln.split() for ln in lines[:n]], dtype=float)
        edges = np.array([ln.split() for ln in lines[n:n + m]], dtype=int)
        xy, part = data[:, :2], data[:, 2].astype(int)
        sizes = np.bincount(part, minlength=3)
        seg = xy[edges]
        cross = part[edges[:, 0]] != part[edges[:, 1]]
        ax.add_collection(LineCollection(seg[~cross], colors="0.75", linewidths=0.35, zorder=1))
        ax.add_collection(LineCollection(seg[cross], colors="0.45", linewidths=0.35, zorder=1))
        for p, key in enumerate("ABC"):
            sel = part == p
            ax.scatter(xy[sel, 0], xy[sel, 1], s=3 if p < 2 else 9, color=COL[key], zorder=2 + p, linewidths=0)
        ax.scatter(*xy[root], marker="*", s=130, color="k", zorder=6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        how = {0: "components", 1: "two BFS levels", 2: "levels + cycle", 3: "heavy vertex"}[case]
        sub = f"|A| = {sizes[0]}, |B| = {sizes[1]}, |C| = {sizes[2]} = {sizes[2] / math.sqrt(n):.2f} sqrt(n)"
        if name != "delaunay_half":
            sub += f"\n{how}: l0 = {l0}, l1 = {l1}, l2 = {l2}"
        ax.set_title(title + "\n" + sub, fontsize=8.5)
        info[name] = dict(n=n, A=int(sizes[0]), B=int(sizes[1]), C=int(sizes[2]), case=how, l0=l0, l1=l1, l2=l2)
    fig.suptitle("Separators found by the Lipton-Tarjan algorithm (A blue, B orange, separator C red, * = BFS root)", fontsize=11)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(os.path.join(FIG, "fig_examples.png"), dpi=150)
    plt.close(fig)
    SUMMARY["examples"] = info


# ----------------------------------------------------------------------------- running time
def runtime_figure(rows, out_name, machine):
    """Running time of Steps 2-10 and of Step 1 versus n; returns per-family numbers."""
    fams = list(dict.fromkeys(r["family"] for r in rows))
    sty = family_style(fams)
    g = group(rows, "family", "n")
    table = {f: {} for f in fams}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for fam in fams:
        ns = np.array(sorted({k[1] for k in g if k[0] == fam}))
        t = np.array([np.median([r["t_total"] for r in g[(fam, n)]]) for n in ns])
        te = np.array([np.median([r["t_embed_lr"] for r in g[(fam, n)]]) for n in ns])
        big = ns >= 16000
        slope = np.polyfit(np.log(ns[big]), np.log(t[big]), 1)[0]
        slope_e = np.polyfit(np.log(ns[big]), np.log(te[big]), 1)[0]
        pick = lambda arr, target: float(1e9 * arr[np.argmin(np.abs(np.log(ns / target)))] / ns[np.argmin(np.abs(np.log(ns / target)))])
        table[fam].update(time_exponent=float(slope), embed_exponent=float(slope_e), seconds_largest=float(t[-1]),
                          ns_per_vertex={"1e3": pick(t, 1e3), "64e3": pick(t, 64e3), "1e6": pick(t, 1.024e6), "4e6": pick(t, 4.096e6)},
                          embed_ns_per_vertex={"1e3": pick(te, 1e3), "64e3": pick(te, 64e3), "1e6": pick(te, 1.024e6), "4e6": pick(te, 4.096e6)})
        axes[0].plot(ns, t, lw=1, ms=4, label=f"{fam} (slope {slope:.2f})", **sty[fam])
        axes[1].plot(ns, 1e9 * t / ns, lw=1, ms=4, label=fam, **sty[fam])
        axes[2].plot(ns, 1e9 * te / ns, lw=1, ms=4, label=f"{fam} (slope {slope_e:.2f})", **sty[fam])
    ref = np.array([1e3, max(r["n"] for r in rows)])
    axes[0].plot(ref, 2e-8 * ref, "k--", lw=1, label="slope 1 (linear time)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("running time of Steps 2-10 (s)")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Steps 2-10: time per vertex (ns)")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Step 1 (planar embedding, LR algorithm): time per vertex (ns)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("number of vertices n")
    fig.suptitle(f"Running time on the {machine} (median of 5 runs, single thread)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, out_name), dpi=150)
    plt.close(fig)
    return table


# ----------------------------------------------------------------------------- scaling
def fig_scaling():
    rows = read("scaling.csv")
    if not rows:
        return
    fams = list(dict.fromkeys(r["family"] for r in rows))
    sty = family_style(fams)
    g = group(rows, "family", "n")
    table = {}
    # ---- separator size and balance ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for fam in fams:
        ns = sorted({k[1] for k in g if k[0] == fam})
        ratio = np.array([[r["sizeC"] / math.sqrt(n) for r in g[(fam, n)]] for n in ns])
        bal = np.array([[max(r["sizeA"], r["sizeB"]) / n for r in g[(fam, n)]] for n in ns])
        for ax, y in zip(axes, (ratio, bal)):
            ax.errorbar(ns, y.mean(1), yerr=[y.mean(1) - y.min(1), y.max(1) - y.mean(1)], label=fam, ms=4, lw=1,
                        capsize=2, **sty[fam])
        table[fam] = dict(max_ratio=float(ratio.max()), mean_ratio_largest_n=float(ratio[-1].mean()),
                          max_balance=float(bal.max()), n_max=int(ns[-1]),
                          cases=sorted({int(r["case"]) for n in ns for r in g[(fam, n)]}))
    axes[0].axhline(BOUND, color="k", ls="--", lw=1.2)
    axes[0].text(axes[0].get_xlim()[0] * 1.3, BOUND * 1.01, r"Theorem 4 / Corollary 2:  $|C| \leq 2\sqrt{2}\,\sqrt{n}$", va="bottom")
    axes[0].set_ylabel(r"separator size  $|C| / \sqrt{n}$")
    axes[0].set_ylim(0, 3.15)
    axes[1].axhline(2 / 3, color="k", ls="--", lw=1.2)
    axes[1].text(axes[1].get_xlim()[0] * 1.3, 2 / 3 + 0.004, r"bound: $\max(|A|, |B|) \leq 2n/3$", va="bottom")
    axes[1].set_ylabel(r"larger part  $\max(|A|, |B|) / n$")
    axes[1].set_ylim(0.3, 0.72)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("number of vertices n")
    axes[1].legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, ncol=3, loc="lower center")
    fig.suptitle("Quality of the separators (mean over BFS roots, bars = min / max)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_separator_quality.png"), dpi=150)
    plt.close(fig)

    # ---- running time ----
    for fam, v in runtime_figure(rows, "fig_runtime.png", "laptop (Core i5-1235U, 12 MB L3 cache)").items():
        table[fam].update(v)
    desk = read("scaling_desktop.csv")
    if desk:
        SUMMARY["scaling_desktop"] = runtime_figure(desk, "fig_runtime_desktop.png", "desktop (Core i7-14700KF, 33 MB L3 cache)")
        SUMMARY["scaling_desktop_all_valid"] = all(r["valid"] == 1 for r in desk)

    # ---- time per step, largest n ----
    steps = [("t_components", "Step 2: components"), ("t_bfs", "Step 3: BFS tree"), ("t_levels", "Steps 4-5: levels"),
             ("t_shrink", "Step 6: shrink"), ("t_triangulate", "Step 7: triangulate"), ("t_cycle", "Steps 8-9: cycle"),
             ("t_finish", "Step 10: partition")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.6))
    bottom = np.zeros(len(fams))
    cmap = plt.get_cmap("Set2")
    for i, (key, lab) in enumerate(steps):
        vals = []
        for fam in fams:
            n = max(k[1] for k in g if k[0] == fam)
            vals.append(np.mean([1e9 * r[key] / n for r in g[(fam, n)]]))
        axes[0].bar(range(len(fams)), vals, bottom=bottom, label=lab, color=cmap(i))
        bottom += np.array(vals)
    axes[0].set_xticks(range(len(fams)))
    axes[0].set_xticklabels([f.replace(" ", "\n") for f in fams], fontsize=7.5)
    axes[0].set_ylabel("time per vertex (ns), largest n")
    axes[0].legend(fontsize=7.5)
    axes[0].set_title("Where the time goes")
    for fam in fams:
        ns = np.array(sorted({k[1] for k in g if k[0] == fam}))
        work = np.array([np.mean([(r["step9_scanned"] + r["step9_path"]) / n for r in g[(fam, n)]]) for n in ns])
        if work.max() > 0:
            axes[1].plot(ns, work, lw=1, ms=4, label=fam, **sty[fam])
        table[fam].update(step9_work_per_vertex=float(work[-1]),
                          step9_iterations_per_vertex=float(np.mean([r["step9_iterations"] / ns[-1] for r in g[(fam, ns[-1])]])))
    axes[1].set_xscale("log")
    axes[1].set_xlabel("number of vertices n")
    axes[1].set_ylabel("Step 9: (edges scanned + path steps) / n")
    axes[1].set_title("Amortised work of Step 9 stays O(1) per vertex")
    axes[1].set_ylim(0)
    axes[1].legend(fontsize=7.5)
    if "operations" in rows[0]:
        for fam in fams:
            ns = np.array(sorted({k[1] for k in g if k[0] == fam}))
            ops = np.array([np.mean([r["operations"] / (r["n"] + r["m"]) for r in g[(fam, n)]]) for n in ns])
            axes[2].plot(ns, ops, lw=1, ms=4, label=fam, **sty[fam])
            table[fam].update(ops_per_vertex_plus_edge_smallest_n=float(ops[0]), ops_per_vertex_plus_edge_largest_n=float(ops[-1]),
                              ops_per_vertex_plus_edge_min=float(ops.min()), ops_per_vertex_plus_edge_max=float(ops.max()))
        axes[2].set_xscale("log")
        axes[2].set_ylim(0)
        axes[2].set_xlabel("number of vertices n")
        axes[2].set_ylabel("elementary steps of Steps 2-10 / (n + m)")
        axes[2].set_title("Machine-independent cost: constant per vertex and edge")
        axes[2].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_steps.png"), dpi=150)
    plt.close(fig)
    SUMMARY["scaling"] = table
    SUMMARY["scaling_all_valid"] = all(r["valid"] == 1 for r in rows)
    SUMMARY["scaling_runs"] = len(rows)


# ----------------------------------------------------------------------------- roots / costs
def fig_roots_costs():
    rows = read("roots.csv")
    crow = read("theorem4_costs.csv")
    if not rows:
        return
    fams = list(dict.fromkeys(r["family"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    g = group(rows, "family")
    data = [[r["sizeC"] / math.sqrt(r["n"]) for r in g[(f,)]] for f in fams]
    axes[0].boxplot(data, showfliers=True, flierprops=dict(ms=2))
    axes[0].axhline(BOUND, color="k", ls="--")
    axes[0].set_ylabel(r"$|C| / \sqrt{n}$")
    axes[0].set_title(f"Separator size for {len(data[0])} random BFS roots (n = {rows[0]['n']})")
    data2 = [[max(r["sizeA"], r["sizeB"]) / r["n"] for r in g[(f,)]] for f in fams]
    axes[1].boxplot(data2, showfliers=True, flierprops=dict(ms=2))
    axes[1].axhline(2 / 3, color="k", ls="--")
    axes[1].set_ylabel(r"$\max(|A|, |B|) / n$")
    axes[1].set_title("Balance for random BFS roots")
    for ax in axes[:2]:
        ax.set_xticks(range(1, len(fams) + 1))
        ax.set_xticklabels([f.replace(" ", "\n") for f in fams], fontsize=7.5)
    SUMMARY["roots"] = {f: dict(mean_ratio=float(np.mean(d)), max_ratio=float(np.max(d)), max_balance=float(np.max(b)))
                        for f, d, b in zip(fams, data, data2)}
    SUMMARY["roots_all_valid"] = all(r["valid"] == 1 for r in rows)
    if crow:
        models = list(dict.fromkeys(r["cost_model"] for r in crow))
        gc = group(crow, "cost_model")
        d3 = [[max(r["costA"], r["costB"]) / r["total"] for r in gc[(m,)]] for m in models]
        axes[2].boxplot(d3, showfliers=True, flierprops=dict(ms=2))
        axes[2].axhline(2 / 3, color="k", ls="--")
        axes[2].set_xticks(range(1, len(models) + 1))
        axes[2].set_xticklabels(models)
        axes[2].set_ylabel("max(cost A, cost B) / total cost")
        axes[2].set_title(f"Theorem 4 with non-uniform vertex costs ({len(crow)} runs, all graph families)")
        SUMMARY["costs"] = {m: dict(max_cost_fraction=float(np.max(d)),
                                    max_ratio=float(max(r["sizeC"] / math.sqrt(r["n"]) for r in gc[(m,)])),
                                    cases=sorted({int(r["case"]) for r in gc[(m,)]})) for m, d in zip(models, d3)}
        SUMMARY["costs_all_valid"] = all(r["valid"] == 1 for r in crow)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_roots_costs.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- corollary 3, theorem 5, theorem 6
def fig_corollaries():
    half = read("corollary3_half.csv")
    fe = read("theorem5_finite_element.csv")
    grid = read("theorem6_grid.csv")
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.7))
    if half:
        fams = list(dict.fromkeys(r["family"] for r in half))
        sty = family_style(fams)
        g = group(half, "family")
        for f in fams:
            rs = sorted(g[(f,)], key=lambda r: r["n"])
            axes[0].plot([r["n"] for r in rs], [r["sizeC"] / math.sqrt(r["n"]) for r in rs], lw=1, ms=4, label=f, **sty[f])
        axes[0].axhline(HALF_BOUND, color="k", ls="--")
        axes[0].text(1100, HALF_BOUND * 0.93, r"bound $2\sqrt{2}/(1-\sqrt{2/3}) = 15.41$")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("n")
        axes[0].set_ylabel(r"$|C| / \sqrt{n}$")
        axes[0].set_ylim(0, 16.5)
        axes[0].set_title("Corollary 3: parts of at most n/2 vertices")
        axes[0].legend(fontsize=7, ncol=2)
        SUMMARY["corollary3"] = dict(max_ratio=max(r["sizeC"] / math.sqrt(r["n"]) for r in half),
                                     max_part=max(max(r["sizeA"], r["sizeB"]) / r["n"] for r in half),
                                     max_rounds=max(r["rounds"] for r in half), all_valid=all(r["valid"] == 1 for r in half),
                                     runs=len(half))
    if fe:
        sks = list(dict.fromkeys(r["skeleton"] for r in fe))
        sty = family_style(sks)
        g = group(fe, "skeleton")
        for s in sks:
            rs = sorted(g[(s,)], key=lambda r: r["n"])
            axes[1].plot([r["n"] for r in rs], [r["sizeC"] / r["bound"] for r in rs], lw=1, ms=4, label=s, **sty[s])
        axes[1].axhline(1, color="k", ls="--")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("n")
        axes[1].set_ylabel(r"$|C| \;/\; (4 \lfloor k/2 \rfloor \sqrt{n})$")
        axes[1].set_ylim(0, 1.1)
        axes[1].set_title("Theorem 5: finite element graphs")
        axes[1].legend(fontsize=7)
        SUMMARY["theorem5"] = dict(max_fraction_of_bound=max(r["sizeC"] / r["bound"] for r in fe),
                                   all_valid=all(r["valid"] == 1 for r in fe), runs=len(fe),
                                   bad_faces_total=sum(r["bad_faces"] for r in fe))
    if grid:
        ex = [r for r in grid if r["kind"] == "exhaustive"]
        al = [r for r in grid if r["kind"] == "algorithm"]
        cmap = plt.get_cmap("viridis")
        ks = sorted({r["k"] for r in ex})
        for i, k in enumerate(ks):
            rs = sorted((r for r in ex if r["k"] == k), key=lambda r: r["sizeA"])
            a = np.array([r["sizeA"] / r["n"] for r in rs])
            axes[2].plot(a, [r["boundary"] / k for r in rs], "o-", ms=3.5, lw=1, color=cmap(i / max(1, len(ks) - 1)),
                         label=f"k = {k}: optimum over all {2 ** (k * k):,} subsets")
        a = np.linspace(0, 0.5, 200)
        axes[2].plot(a, np.minimum(0.5, np.sqrt(a)), "k--", lw=1.3, label=r"Theorem 6: $\min(1/2, \sqrt{\alpha})$")
        axes[2].set_xlabel(r"$\alpha = |A| / n$")
        axes[2].set_ylabel("(vertices adjacent to A) / k")
        axes[2].set_title("Theorem 6 on k x k grids: exhaustive minimum vs lower bound")
        axes[2].legend(fontsize=7.5)
        axes[3].scatter([r["bound"] / r["k"] for r in al], [r["boundary"] / r["k"] for r in al], s=8, c=np.log2([r["k"] for r in al]),
                        cmap="viridis")
        axes[3].plot([0, 0.55], [0, 0.55], "k--", lw=1, label="lower bound of Theorem 6")
        axes[3].set_xlim(0, 0.55)
        axes[3].legend(fontsize=8, loc="lower right")
        axes[3].set_xlabel(r"lower bound  $\min(1/2, \sqrt{|A|/n})$")
        axes[3].set_ylabel("boundary of the smaller part found / k")
        axes[3].set_title("Separators found by the algorithm on grids (k = 4 ... 160)")
        SUMMARY["theorem6"] = dict(
            exhaustive_ok=all(r["boundary"] >= r["bound"] - 1e-9 for r in ex),
            exhaustive_min_slack=min(r["boundary"] - r["bound"] for r in ex),
            exhaustive_k=ks, algorithm_ok=all(r["boundary"] >= r["bound"] - 1e-9 for r in al),
            algorithm_min_ratio=min(r["boundary"] / r["bound"] for r in al if r["bound"] > 0),
            algorithm_mean_ratio=float(np.mean([r["boundary"] / r["bound"] for r in al if r["bound"] > 0])))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_corollaries.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_examples()
    fig_scaling()
    fig_roots_costs()
    fig_corollaries()
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1)
    print(json.dumps(SUMMARY, indent=1)[:6000])
