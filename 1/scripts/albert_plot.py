#!/usr/bin/env python3
"""Albert, Jeong & Barabasi 2000 - figures of the reproduction.

Reads results/albert_models.npz and results/albert_real*.npz and writes
figures/albert_fig1.png ... albert_fig4.png, albert_finite_size.png and
results/albert_summary.json (the numbers quoted in the report)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from netrepro import generators as gen
from netrepro.layout import spring_layout
from netrepro.util import fig, res

BLUE, RED = "#1f4fd8", "#e0281f"
plt.rcParams.update({"font.size": 9})
SUM = {}


def mean_curve(a):
    with np.errstate(invalid="ignore"):
        return np.nanmean(a, axis=0)


def peak(f, s, fmin=0.0, fmax=1.0):
    sel = (f >= fmin) & (f <= fmax) & np.isfinite(s)
    i = np.argmax(s[sel])
    return float(f[sel][i]), float(s[sel][i])


# ----------------------------------------------------------------------------- Fig. 1
def figure1(M):
    rng = np.random.default_rng(7)
    n, links = 130, 215
    fig_, axes = plt.subplots(1, 2, figsize=(9.5, 4.9))
    out = {}
    for ax, model, title in zip(axes, ("E", "SF"), ("Exponential", "Scale-free")):
        # draw a typical realisation (reached fraction closest to the ensemble mean)
        best = None
        for _ in range(60):
            s, d = gen.er_gnm(n, links, rng) if model == "E" else gen.ba_exact_links(n, links, rng)
            deg = np.bincount(np.r_[s, d], minlength=n)
            top = np.lexsort((rng.random(n), -deg))[:5]
            nb = np.zeros(n, bool)
            for a, b in zip(s, d):
                if a in top:
                    nb[b] = True
                if b in top:
                    nb[a] = True
            nb[top] = False
            target = float(M[f"fig1_reached_{model}"][0])
            if best is None or abs(nb.mean() - target) < abs(best[4].mean() - target):
                best = (s, d, deg, top, nb)
        s, d, deg, top, nb = best
        pos = spring_layout(n, s, d, seed=4, iters=500)
        for a, b in zip(s, d):
            ax.plot(pos[[a, b], 0], pos[[a, b], 1], "-", color="0.55", lw=0.5, zorder=1)
        other = ~nb
        other[top] = False
        ax.scatter(pos[other, 0], pos[other, 1], s=16, color="k", zorder=2)
        ax.scatter(pos[nb, 0], pos[nb, 1], s=20, color="#2ca02c", zorder=3)
        ax.scatter(pos[top, 0], pos[top, 1], s=46, color=RED, zorder=4)
        ax.set_title(f"{title}: the 5 most connected nodes (red) reach {100 * nb.mean():.0f}% of the nodes (green)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        out[model] = dict(this_realisation=float(nb.mean()), ensemble_mean=float(M[f"fig1_reached_{model}"][0]),
                          ensemble_std=float(M[f"fig1_reached_{model}"][1]), max_degree=int(deg.max()))
    fig_.suptitle("Fig. 1 - exponential vs scale-free network, both with 130 nodes and 215 links")
    fig_.tight_layout()
    fig_.savefig(fig("albert_fig1.png"), dpi=160)
    plt.close(fig_)
    SUM["fig1"] = out


# ----------------------------------------------------------------------------- Fig. 2
def figure2(M, R, R2):
    n = int(M["n_main"])
    f = M["f_diam"]
    fig_ = plt.figure(figsize=(11.5, 8))
    ax = fig_.add_subplot(2, 1, 1)
    styles = {("E", "failure"): ("^", BLUE, "E failure"), ("SF", "failure"): ("s", BLUE, "SF failure"),
              ("E", "attack"): ("D", RED, "E attack"), ("SF", "attack"): ("o", RED, "SF attack")}
    d = {}
    for (model, mode), (mk, col, lab) in styles.items():
        y = M[f"{model}_{mode}_{n}_d"]
        d[(model, mode)] = y.mean(0)
        ax.errorbar(f, y.mean(0), yerr=y.std(0, ddof=1) / np.sqrt(len(y)), fmt=mk, mfc="none", color=col, ms=5, lw=0.8, label=lab)
    for model, mk in (("E", "D"), ("SF", "o")):
        y = M[f"{model}_attack_r_{n}_d"].mean(0)
        ax.plot(f, y, mk, color="#f4a09b", ms=3, label=f"{model} attack, degrees recalculated")
    ax.set_xlabel("f (fraction of removed nodes)")
    ax.set_ylabel("diameter d")
    ax.set_title(f"a   model networks, N = {n:,}, <k> = 4 (mean of {len(M[f'E_failure_{n}_d'])} networks)")
    ax.legend(ncol=3, fontsize=8)
    SUM["fig2a"] = {
        "d0_E": float(d[("E", "failure")][0]), "d0_SF": float(d[("SF", "failure")][0]),
        "d_E_failure_5pct": float(d[("E", "failure")][-1]), "d_E_attack_5pct": float(d[("E", "attack")][-1]),
        "d_SF_failure_5pct": float(d[("SF", "failure")][-1]), "d_SF_attack_5pct": float(d[("SF", "attack")][-1]),
        "SF_attack_ratio_5pct": float(d[("SF", "attack")][-1] / d[("SF", "attack")][0]),
        "SF_failure_ratio_5pct": float(d[("SF", "failure")][-1] / d[("SF", "failure")][0]),
        "mean_degree_E": float(M[f"E_failure_{n}_kmean"].mean()), "mean_degree_SF": float(M[f"SF_failure_{n}_kmean"].mean())}
    # b: Internet
    ax = fig_.add_subplot(2, 2, 3)
    fi = R["inet_f_diam"]
    ax.plot(fi, R["inet_d_failure"].mean(0), "s", mfc="none", color=BLUE, ms=5, label="Failure")
    ax.plot(fi, R["inet_d_attack"].mean(0), "o", mfc="none", color=RED, ms=5, label="Attack")
    ax.plot(fi, R["inet_d_attack_r"], "o", color="#f4a09b", ms=3, label="Attack, degrees recalculated")
    ax.set_xlabel("f")
    ax.set_ylabel("d")
    ax.set_title(f"b   Internet (AS level, {int(R['inet_n']):,} nodes, {int(R['inet_links']):,} links)")
    ax.legend(fontsize=8)
    da = R["inet_d_attack"].mean(0)
    SUM["fig2b"] = dict(d0=float(da[0]), d_failure_2p5pct=float(R["inet_d_failure"].mean(0)[-1]),
                        d_attack_2p5pct=float(da[-1]), d_attack_max=float(da.max()), f_at_max=float(fi[da.argmax()]),
                        ratio_attack=float(da.max() / da[0]), nodes=int(R["inet_n"]), links=int(R["inet_links"]),
                        snapshot=str(R["inet_name"]))
    # c: WWW
    ax = fig_.add_subplot(2, 2, 4)
    fw = R["www_f_diam"]
    ax.plot(fw, R["www_d_failure"].mean(0), "s", mfc="none", color=BLUE, ms=5, label="Failure")
    ax.plot(fw, R["www_d_attack"].mean(0), "o", mfc="none", color=RED, ms=5, label="Attack (largest k_out first)")
    if R2 is not None:
        ax.plot(fw, R2["www_d_attack_ktot"].mean(0), "o", color="#f4a09b", ms=4, label="Attack (largest k_in + k_out first)")
    ax.set_xlabel("f")
    ax.set_ylabel("d")
    ax.set_title(f"c   WWW (nd.edu, {int(R['www_n']):,} documents)")
    ax.legend(fontsize=8)
    SUM["fig2c"] = dict(d0=float(R["www_d_failure"].mean(0)[0]), d_failure_2pct=float(R["www_d_failure"].mean(0)[-1]),
                        d_attack_kout_max=float(R["www_d_attack"].mean(0).max()),
                        d_attack_ktot_max=None if R2 is None else float(R2["www_d_attack_ktot"].mean(0).max()),
                        nodes=int(R["www_n"]), links_raw=int(R["www_links"]), links_distinct=int(R["www_arcs"]))
    fig_.suptitle("Fig. 2 - diameter d (average shortest path) versus the fraction f of removed nodes")
    fig_.tight_layout()
    fig_.savefig(fig("albert_fig2.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- Fig. 3
def figure3(M, R, R2):
    n = int(M["n_main"])
    f = M["f_frag"]
    fig_, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    out = {}
    for ax, model, title, xmax in ((axes[0, 0], "E", "a   exponential network (E)", 1.0), (axes[0, 1], "SF", "b   scale-free network (SF)", 1.0)):
        for mode, col, mk in (("failure", BLUE, "s"), ("attack", RED, "o")):
            S = mean_curve(M[f"{model}_{mode}_{n}_S"])
            s = mean_curve(M[f"{model}_{mode}_{n}_s"])
            step = 10
            ax.plot(f[::step], S[::step], mk, mfc="none", color=col, ms=4, label=f"S, {mode}")
            ax.plot(f[::step], s[::step], mk, color=col, ms=2.5, label=f"<s>, {mode}")
            fc, smax = peak(f, s, 0.02, 0.98)
            out[f"{model}_{mode}"] = dict(fc_from_peak_of_s=fc, s_max=smax, S_at_0p05=float(S[50]), S_at_0p18=float(S[180]),
                                          S_at_0p28=float(S[280]), S_at_0p45=float(S[450]), S_at_0p75=float(S[750]))
            ax.axvline(fc, color=col, lw=0.6, ls=":")
        S = mean_curve(M[f"{model}_attack_r_{n}_S"])
        s = mean_curve(M[f"{model}_attack_r_{n}_s"])
        ax.plot(f, S, "-", color="#f4a09b", lw=1, label="S, attack (recalculated degrees)")
        out[f"{model}_attack_r"] = dict(fc_from_peak_of_s=peak(f, s, 0.02, 0.98)[0], s_max=peak(f, s, 0.02, 0.98)[1])
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 2.6)
        ax.set_xlabel("f")
        ax.set_ylabel("S and <s>")
        ax.set_title(title + f", N = {n:,} (grey: the range of f plotted in the paper)")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.axvspan(0, 0.45, color="0.93", zorder=0)        # the range of f shown in the paper
    SUM["fig3ab"] = out
    # c: Internet
    ax = axes[1, 0]
    fi = R["inet_f_frag"]
    out = {}
    for mode, col, mk in (("failure", BLUE, "s"), ("attack", RED, "o")):
        S = mean_curve(R[f"inet_S_{mode}"])
        s = mean_curve(R[f"inet_s_{mode}"])
        step = 12
        ax.plot(fi[::step], S[::step], mk, mfc="none", color=col, ms=4, label=f"S, {mode}")
        ax.plot(fi[::step], s[::step], mk, color=col, ms=2.5, label=f"<s>, {mode}")
        fc, smax = peak(fi, s, 0.005, 0.5)
        out[mode] = dict(fc_from_peak_of_s=fc, s_max=smax, S_at_0p03=float(S[int(0.03 * len(fi))]), S_at_0p1=float(S[int(0.1 * len(fi))]))
    ax.set_xlim(0, 0.15)
    ax.set_ylim(0, 2)
    ax.set_xlabel("f")
    ax.set_ylabel("S and <s>")
    ax.set_title("c   Internet")
    ax.legend(fontsize=7.5)
    SUM["fig3c"] = out
    # d: WWW
    ax = axes[1, 1]
    fw = R["www_f_frag"]
    out = {}
    for mode, col, mk, lab in (("failure", BLUE, "s", "failure"), ("attack", RED, "o", "attack (k_out)")):
        S = mean_curve(R[f"www_S_{mode}"])
        s = mean_curve(R[f"www_s_{mode}"])
        step = 600
        ax.plot(fw[::step], S[::step], mk, mfc="none", color=col, ms=4, label=f"S, {lab}")
        ax.plot(fw[::step], s[::step], mk, color=col, ms=2.5, label=f"<s>, {lab}")
        k = int(0.067 * int(R["www_n"]))
        out[mode] = dict(S_at_0p02=float(S[int(0.02 * int(R['www_n']))]), S_at_0p067=float(S[k]), S_at_0p12=float(S[int(0.12 * int(R['www_n']))]),
                         s_at_0p01=float(s[int(0.01 * int(R['www_n']))]), s_max_beyond_0p005=peak(fw, s, 0.005, 1.0)[1])
    if R2 is not None:
        S = mean_curve(R2["www_S_attack_ktot"])
        s = mean_curve(R2["www_s_attack_ktot"])
        f2 = R2["www_f_frag"]
        ax.plot(f2, S, "-", color="#f4a09b", lw=1.2, label="S, attack (k_in + k_out)")
        ax.plot(f2, s, "--", color="#f4a09b", lw=1.0, label="<s>, attack (k_in + k_out)")
        nw = int(R["www_n"])
        out["attack_ktot"] = dict(S_at_0p067=float(S[int(0.067 * nw)]), S_at_0p12=float(S[int(0.12 * nw)]),
                                  s_max_beyond_0p005=peak(f2, s, 0.005, 1.0)[1])
    ax.set_xlim(0, 0.13)
    ax.set_ylim(0, 3)
    ax.set_xlabel("f")
    ax.set_ylabel("S and <s>")
    ax.set_title("d   WWW (clusters = weakly connected components)")
    ax.legend(fontsize=7.5)
    SUM["fig3d"] = out
    fig_.suptitle("Fig. 3 - fragmentation: relative size S of the largest cluster (open symbols) and average size <s> "
                  "of the isolated clusters (filled)")
    fig_.tight_layout()
    fig_.savefig(fig("albert_fig3.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- Fig. 4
def figure4(M):
    n = int(M["n_main"])
    fd = M["f_dist"]
    fig_, axes = plt.subplots(2, 3, figsize=(12, 7))
    out = {}
    for row, (mode, col, lab) in enumerate((("attack", RED, "attack"), ("failure", BLUE, "failure"))):
        hist = M[f"SF_{mode}_{n}_hist"]
        reps = int(M[f"SF_{mode}_{n}_hist_reps"])
        for j, f in enumerate(fd):
            ax = axes[row, j]
            h = hist[j]
            sizes = np.flatnonzero(h)
            ax.loglog(sizes, h[sizes] / h.sum(), "o", color=col, mfc="none", ms=4)
            ax.set_xlim(0.7, 2 * n)
            ax.set_ylim(1e-6, 2)
            ax.set_title(f"scale-free network under {lab}, f = {f:g}")
            ax.set_xlabel("cluster size s")
            ax.set_ylabel("fraction of clusters")
            # largest cluster: mean over realisations = sum of the top `reps` sizes / reps
            top = np.repeat(sizes, h[sizes].astype(int))[-reps:]
            rest = np.repeat(sizes, h[sizes].astype(int))[:-reps]
            out[f"{mode}_f{f:g}"] = dict(largest_mean=float(top.mean()), largest_isolated=int(rest.max()) if len(rest) else 0,
                                         mean_isolated=float(rest.mean()) if len(rest) else 0.0)
            ax.text(0.97, 0.93, f"largest cluster: {top.mean():.0f}\nlargest other fragment: {out[f'{mode}_f{f:g}']['largest_isolated']}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8)
    SUM["fig4"] = out
    fig_.suptitle(f"Fig. 4 - cluster size distributions of the scale-free network (N = {n:,}); top: attack, bottom: random failures")
    fig_.tight_layout()
    fig_.savefig(fig("albert_fig4.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- size independence
def finite_size(M):
    sizes = sorted(set(M["sizes"].tolist()) | {int(M["n_main"])})
    f = M["f_frag"]
    fig_, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    cmap = plt.get_cmap("viridis")
    out = {}
    for ax, (model, mode) in zip(axes[:3], (("E", "failure"), ("E", "attack"), ("SF", "attack"))):
        for i, n in enumerate(sizes):
            c = cmap(i / (len(sizes) - 1))
            ax.plot(f, mean_curve(M[f"{model}_{mode}_{n}_S"]), "-", color=c, lw=1.2, label=f"S, N = {n:,}")
            s = mean_curve(M[f"{model}_{mode}_{n}_s"])
            ax.plot(f, s, "--", color=c, lw=1.0)
            out[f"{model}_{mode}_{n}"] = peak(f, s, 0.02, 0.98)[0]
        ax.set_xlim(0, 1.0 if mode == "failure" else 0.6)
        ax.set_ylim(0, 2.6)
        ax.set_xlabel("f")
        ax.set_title(f"{model}, {mode}: S (solid) and <s> (dashed)")
        ax.legend(fontsize=7.5)
    ax = axes[3]
    fdm = M["f_diam"]
    for i, n in enumerate(sizes):
        c = cmap(i / (len(sizes) - 1))
        ax.plot(fdm, M[f"SF_attack_{n}_d"].mean(0), "o-", color=c, ms=3, lw=0.8, label=f"SF attack, N = {n:,}")
        ax.plot(fdm, M[f"SF_failure_{n}_d"].mean(0), "s--", color=c, ms=3, lw=0.8)
        out[f"d0_SF_{n}"] = float(M[f"SF_failure_{n}_d"].mean(0)[0])
        out[f"d0_E_{n}"] = float(M[f"E_failure_{n}_d"].mean(0)[0])
    ax.set_xlabel("f")
    ax.set_ylabel("d")
    ax.set_title("diameter of SF: attack (solid), failure (dashed)")
    ax.legend(fontsize=7.5)
    SUM["finite_size"] = out
    fig_.suptitle("Dependence on the system size (the paper: curves for N = 1,000, 5,000, 20,000 overlap, apart from a logarithmic size correction of d)")
    fig_.tight_layout()
    fig_.savefig(fig("albert_finite_size.png"), dpi=150)
    plt.close(fig_)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else res("albert_models.npz")
    M = np.load(path)
    R = np.load(res("albert_real.npz"))
    R2 = np.load(res("albert_real_ktot.npz")) if os.path.exists(res("albert_real_ktot.npz")) else None
    figure1(M)
    figure2(M, R, R2)
    figure3(M, R, R2)
    figure4(M)
    finite_size(M)
    with open(res("albert_summary.json"), "w") as f:
        json.dump(SUM, f, indent=1)
    print(json.dumps(SUM, indent=1))


if __name__ == "__main__":
    main()
