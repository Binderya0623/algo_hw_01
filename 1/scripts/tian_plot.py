#!/usr/bin/env python3
"""Tian et al. 2017 - figures of the reproduction (Figs 2-5 and SI Figs 14/15).

Inputs (results/):  tian_theory.npz, tian_theory_summary.json,
                    tian_models_N*.npz (simulations), tian_critical_N*.npz,
                    tian_real_networks.csv
Outputs: figures/tian_fig2.png ... tian_fig5.png, tian_sim_vs_theory.png and
results/tian_summary.json (numbers quoted in the report)."""
import csv
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from netrepro import generators as gen
from netrepro import kernels as K
from netrepro import theory as th
from netrepro.graphio import csr
from netrepro.layout import spring_layout
from netrepro.stats import mean_sem
from netrepro.util import fig, res

plt.rcParams.update({"font.size": 9})
KINDS = [("ER", None, "#e4572e", "P", "Erdős–Rényi"), ("SF4.0", 4.0, "#2e9e4f", "^", "Scale-free λ = 4.0"),
         ("SF3.0", 3.0, "#2a7fd4", "o", "Scale-free λ = 3.0"), ("SF2.5", 2.5, "#e0a81c", "s", "Scale-free λ = 2.5")]
SUM = {}


def dist_of(lam, c):
    return th.Poisson(c) if lam is None else th.StaticSF(c, lam)


def load_sims():
    """All simulation files, largest N first: list of (N, npz)."""
    out = []
    for path in glob.glob(res("tian_models_N*.npz")):
        d = np.load(path)
        out.append((int(d["n"]), d))
    return sorted(out, key=lambda x: -x[0])


# ----------------------------------------------------------------------------- Fig. 3
def figure3(T, J, sims):
    fig_ = plt.figure(figsize=(13.5, 9.5))
    # --- a ---
    ax = fig_.add_subplot(2, 2, 1)
    c = T["c_nap"]
    sel = c <= 5
    ax.axvspan(0, 1, color="0.85", zorder=0)
    ax.axvspan(1, 5, color="#eaf1fb", zorder=0)
    ax.plot(c[sel], T["ER_nap"][sel], color="#e4572e", lw=1.8, label=r"$n_{AP}$ (theory)")
    ax.axvline(J["c_AP_ER"], color="k", ls=":", lw=1)
    ax.text(J["c_AP_ER"] + 0.05, 0.012, r"$c_{AP}$ = %.5f" % J["c_AP_ER"])
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("c")
    ax.set_ylabel(r"$n_{AP}$")
    ax2 = ax.twinx()
    g = T["ER_ngcc0"][sel]
    cc = c[sel]
    m = cc >= 1
    ax2.plot(cc[m], g[m] ** 2, "--", color="#e8b21e", lw=1.3, label="P(type-I link): both ends in the GCC")
    ax2.plot(cc[m], 1 - g[m] ** 2, "--", color="#28b5b5", lw=1.3, label="P(type-II link)")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("probability of adding a type-I / type-II link")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.set_title("a   Erdős–Rényi: fraction of articulation points")
    # --- b ---
    ax = fig_.add_subplot(2, 2, 2)
    out = {}
    for name, lam, col, mk, lab in KINDS:
        ax.plot(c, T[f"{name}_nap"] if name != "ER" else T["ER_nap"], color=col, lw=1.5)
        for k, (n, d) in enumerate(sims):
            cs = d[f"{name}_c"]
            m_, s_ = mean_sem(d[f"{name}_nap_t"][:, :, 0], axis=1)
            keep = (cs <= 10) & (np.abs(cs * 4 - np.round(cs * 4)) < 1e-6)
            if k == 0:
                ax.errorbar(cs[keep], m_[keep], yerr=s_[keep], fmt=mk, color=col, mfc="none", ms=4.5, lw=0.8,
                            label=f"{lab}: line = theory, symbols = simulation")
            elif k == 1:
                ax.plot(cs[keep], m_[keep], ".", color=col, ms=2.5)
            theo = np.array([th.n_ap0(dist_of(lam, x)) for x in cs])
            out.setdefault(f"N{n}", dict(reps=int(d["reps"])))[name] = dict(
                max_abs_dev=float(np.max(np.abs(m_ - theo))), max_sem=float(s_.max()),
                c_at_max_dev=float(cs[np.argmax(np.abs(m_ - theo))]),
                peak_sim_c=float(cs[np.argmax(m_)]), peak_sim=float(m_.max()),
                peak_theory_c=float(J[f"c_AP_{name}"]), peak_theory=float(J[f"n_AP_max_{name}"]))
        if not sims:
            ax.plot([], [], color=col, label=lab)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("c")
    ax.set_ylabel(r"$n_{AP}$")
    if sims:
        extra = f"\ndots: N = {sims[1][0]:,}, {int(sims[1][1]['reps'])} realisations" if len(sims) > 1 else ""
        ax.set_title(f"b   theory (N = ∞) and simulation (symbols: N = {sims[0][0]:,}, {int(sims[0][1]['reps'])} realisations){extra}",
                     fontsize=9)
        SUM["fig3b"] = out
    ax.legend(fontsize=8)
    # --- c-f: small Erdős–Rényi networks ---
    rng = np.random.default_rng(12)
    n = 100
    for i, cval in enumerate((0.8, 1.1, J["c_AP_ER"], 4.0)):
        ax = fig_.add_subplot(2, 4, 5 + i)
        s, d = gen.er_gnm(n, int(round(cval * n / 2)), rng)
        indptr, indices = csr(n, s, d)
        alive = np.ones(n, bool)
        ap = K.articulation_points(indptr, indices, alive)
        lab_, sz = K.connected_components(indptr, indices, alive)
        big = lab_ == np.argmax(sz)
        pos = spring_layout(n, s, d, seed=5, iters=400, gravity=1.5)
        if cval > 1:
            ax.scatter(pos[big, 0], pos[big, 1], s=260, color="#dfe9f8", zorder=0, linewidths=0)
        for a, b in zip(s, d):
            ax.plot(pos[[a, b], 0], pos[[a, b], 1], "-", color="0.35", lw=0.6, zorder=1)
        ax.scatter(pos[~ap, 0], pos[~ap, 1], s=9, color="k", zorder=2)
        ax.scatter(pos[ap, 0], pos[ap, 1], s=22, color="#e4572e", zorder=3)
        ax.set_title(("c = %.3g" % cval) + f":  {ap.sum()} APs, GCC = {sz.max()} of {n} nodes", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig_.suptitle("Fig. 3 - fraction of articulation points in Erdős–Rényi and scale-free (static model) networks; "
                  "bottom: articulation points (red) in small ER networks, largest component shaded")
    fig_.tight_layout()
    fig_.savefig(fig("tian_fig3.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- Fig. 4
def figure4(T, J, sims):
    cstar = J["c_star_ER"]
    fig_ = plt.figure(figsize=(14, 11))
    gs = fig_.add_gridspec(6, 2)
    # --- a ---
    ax = fig_.add_subplot(gs[0:2, 0])
    c = T["fig4_c"]
    g = T["fig4_ngcc_t"]
    ax.plot(c, g[:, 0], color="#f39c12", lw=1.6, label="ordinary percolation, t = 0")
    for t in range(1, g.shape[1]):
        ax.plot(c, g[:, t], color="0.6", lw=0.8, label="GCC percolation, t = 1, ..., 10" if t == 1 else None)
    ax.plot(c, T["fig4_nrgb"], color="k", lw=2.2, label="RGB percolation, t = ∞")
    if sims:
        n, d = sims[0]
        cs = d["ER_c"]
        keep = np.abs(cs * 4 - np.round(cs * 4)) < 1e-6
        for t, mk in ((0, "o"), (1, "s"), (2, "^"), (5, "v")):
            ax.plot(cs[keep & (cs <= 5)], d["ER_ngcc_t"][:, :, t].mean(1)[keep & (cs <= 5)], mk, ms=3, mfc="none", color="#555555", mew=0.6)
        ax.plot(cs[cs <= 5], d["ER_nrgb"].mean(1)[cs <= 5], "D", ms=3.5, mfc="none", color="#c0392b", mew=0.8,
                label=f"simulation, N = {n:,} (t = 0, 1, 2, 5 grey; t = ∞ red)")
    ax.axvline(cstar, color="k", ls=":", lw=0.8)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1)
    ax.set_ylabel(r"$n_{GCC}(t, c)$")
    ax.set_title("a   size of the giant component after t steps of GAPR (Erdős–Rényi)")
    ax.legend(fontsize=7.5, loc="upper left")
    # --- b ---
    ax = fig_.add_subplot(gs[2:4, 0])
    ax.semilogy(c, T["fig4_T"], color="#d81b9a", lw=1.6, label=r"$T(c)$, $c < c^*$")
    ax.semilogy(c, T["fig4_Ttilde"], color="#12b3b3", lw=1.6, label=r"$\tilde T(c)$, $c > c^*$")
    if sims:
        n, d = sims[0]
        cs = d["ER_c"]
        keep = cs < cstar - 0.01
        ax.semilogy(cs[keep], d["ER_T"].mean(1)[keep], "o", ms=3.5, mfc="none", color="#7b1fa2",
                    label=f"simulation: mean number of steps, N = {n:,}")
    ax.axvline(cstar, color="k", ls=":", lw=0.8)
    ax.text(cstar + 0.04, 1.2, r"$c^*$ = %.5f" % cstar)
    ax.set_xlim(0, 5)
    ax.set_ylim(0.8, 400)
    ax.set_xlabel("c")
    ax.set_ylabel(r"$T(c)$, $\tilde T(c)$")
    ax.set_title("b   number of GAPR steps")
    ax.legend(fontsize=8)
    # --- c ---
    sub = gs[4:6, 0].subgridspec(1, 2, wspace=0.42)
    ax = fig_.add_subplot(sub[0, 0])
    dl = T["scal_delta"]
    for t in range(T["scal_ngcc_t"].shape[0]):
        ax.loglog(dl, T["scal_ngcc_t"][t], color="0.6", lw=0.8)
    ax.loglog(dl, T["scal_nrgb"], color="k", lw=2)
    ax.loglog(dl, 0.9 * dl, "k:", lw=0.8)
    ax.loglog(dl, 1.4 * np.sqrt(dl), "k:", lw=0.8)
    ax.text(2e-3, 6e-4, "slope 1")
    ax.text(2e-4, 3.5e-2, "slope 1/2")
    ax.set_xlabel(r"$c - c^*(t)$")
    ax.set_ylabel(r"$n_{GCC}(t,c)$ (grey),  $n_{RGB}(c)-\Delta$ (black)", fontsize=8)
    ax.set_title(r"c   $\beta_{GCC}$ = %.3f,  $\beta_{RGB}$ = %.3f" % (np.mean(J["beta_GCC_t"]), J["beta_RGB"]), fontsize=9)
    ax = fig_.add_subplot(sub[0, 1])
    ax.loglog(dl, T["scal_T"], color="#d81b9a", lw=1.6, label=r"$T$")
    ax.loglog(dl, T["scal_Ttilde"], color="#12b3b3", lw=1.6, label=r"$\tilde T$")
    ax.loglog(dl, 2.2 * dl ** -0.5, "k:", lw=0.8)
    ax.text(1.2e-3, 90, "slope -1/2")
    ax.set_xlabel(r"$|c - c^*|$")
    ax.set_ylabel(r"$T(c)$, $\tilde T(c)$")
    ax.set_title(r"d   $\gamma_-$ = %.3f,  $\gamma_+$ = %.3f" % (J["gamma_minus"], J["gamma_plus"]), fontsize=9)
    ax.legend(fontsize=8)
    # --- e, f, g ---
    tt = np.arange(len(T["temp_crit_nap"]))
    axe = fig_.add_subplot(gs[0:2, 1])
    axf = fig_.add_subplot(gs[2:4, 1])
    axg = fig_.add_subplot(gs[4:6, 1])
    offs = T["temp_offsets"]

    def eta(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            e = a[1:] / a[:-1]
        e[a[1:] < 1e-13] = np.nan
        return e

    for k in range(len(offs)):
        al = 0.35 + 0.65 * k / (len(offs) - 1)
        axe.semilogx(tt[1:], T["temp_sub_ngcc"][k][1:], color="#d81b9a", lw=1, alpha=al)
        axe.semilogx(tt[1:], T["temp_sup_ngcc"][k][1:], color="#12b3b3", lw=1, alpha=al)
        axf.loglog(tt[1:], T["temp_sub_nap"][k][1:], color="#d81b9a", lw=1, alpha=al)
        axf.loglog(tt[1:], T["temp_sup_nap"][k][1:], color="#12b3b3", lw=1, alpha=al)
        axg.semilogx(tt[1:], eta(T["temp_sub_nap"][k]), color="#d81b9a", lw=1, alpha=al)
        axg.semilogx(tt[1:], eta(T["temp_sup_nap"][k]), color="#12b3b3", lw=1, alpha=al)
    axe.semilogx(tt[1:], T["temp_crit_ngcc"][1:], "k", lw=1.6, label="at criticality")
    axe.plot([], [], color="#12b3b3", label=r"$c - c^* = +2^k \times 10^{-5}$, k = 4, 6, 8, 10, 12")
    axe.plot([], [], color="#d81b9a", label=r"$c - c^* = -2^k \times 10^{-5}$")
    axf.loglog(tt[1:], T["temp_crit_nap"][1:], "k", lw=1.6)
    axf.loglog(tt[30:], 0.9 * T["temp_crit_nap"][100] * (tt[30:] / 100.0) ** -2.0, "k:", lw=0.9)
    axf.text(150, 3e-4, r"$t^{-2}$   (fit: $z$ = %.3f)" % J["z_exponent"])
    axg.semilogx(tt[1:], eta(T["temp_crit_nap"]), "k", lw=1.6)
    axg.axhline(1, color="k", ls="--", lw=0.7)
    for a in (axe, axf, axg):
        a.set_xlim(1, 1000)
    axe.set_ylim(0, 1)
    axe.set_ylabel(r"$n_{GCC}(t, c)$")
    axe.legend(fontsize=7.5)
    axe.set_title("e   temporal behaviour near the RGB percolation transition")
    axf.set_ylim(1e-6, 3e-2)
    axf.set_ylabel(r"$n_{AP}(t, c)$")
    axf.set_title("f")
    axg.set_ylim(0.4, 1.2)
    axg.set_ylabel(r"$\eta(t, c) = n_{AP}(t) / n_{AP}(t-1)$")
    axg.set_xlabel("t")
    axg.set_title("g")
    fig_.suptitle("Fig. 4 - percolation transitions associated with greedy articulation points removal (theory, N = ∞)")
    fig_.tight_layout()
    fig_.savefig(fig("tian_fig4.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- Fig. 5
def figure5(T, J, sims):
    fig_, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    ax = axes[0]
    out = {}
    for name, lam, col, mk, lab in KINDS:
        ax.plot(T[f"{name}_c_rgb"], T[f"{name}_nrgb"], color=col, lw=1.5)
        for k, (n, d) in enumerate(sims):
            cs = d[f"{name}_c"]
            m_, s_ = mean_sem(d[f"{name}_nrgb"], axis=1)
            if k == 0:
                ax.errorbar(cs, m_, yerr=s_, fmt=mk, color=col, mfc="none", ms=4.5, lw=0.8, label=lab)
            theo = np.array([th.gapr_dynamics(dist_of(lam, x), tol=1e-13)["n_rgb"] for x in cs])
            away = np.abs(cs - J[f"c_star_{name}"]) > 0.25
            out.setdefault(f"N{n}", dict(reps=int(d["reps"])))[name] = dict(
                c_star_theory=float(J[f"c_star_{name}"]), jump_theory=float(J[f"Delta_{name}"]),
                max_abs_dev_beyond_0p25_of_cstar=float(np.max(np.abs(m_ - theo)[away])),
                c_at_max_dev=float(cs[away][np.argmax(np.abs(m_ - theo)[away])]),
                largest_c_without_rgb_sim=float(cs[m_ < 0.05].max()), smallest_c_with_rgb_sim=float(cs[m_ > 0.2].min()),
                n_rgb_sim_at_theoretical_cstar=float(m_[np.argmin(np.abs(cs - J[f"c_star_{name}"]))]))
        if not sims:
            ax.plot([], [], color=col, label=lab)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1)
    ax.set_xlabel("c")
    ax.set_ylabel(r"$n_{RGB}$")
    ax.legend(fontsize=8, loc="lower right", title="lines: theory (N = ∞); symbols: simulation" if sims else None, title_fontsize=8)
    if sims:
        SUM["fig5a"] = out
        ax.set_title(f"a   residual giant bicomponent: theory and simulation (N = {sims[0][0]:,}, {int(sims[0][1]['reps'])} realisations)")
    crit = sorted(glob.glob(res("tian_critical_N*.npz")), key=lambda p: -int(np.load(p)["n"]))
    if crit:
        ins = ax.inset_axes([0.69, 0.40, 0.29, 0.36])
        cinfo = {}
        for i, path in enumerate(crit[:2]):
            d = np.load(path)
            x = d["n_rgb"]
            ins.hist(x, bins=np.linspace(0, 0.5, 51), weights=np.full(len(x), 1.0 / len(x)), histtype="stepfilled" if i == 0 else "step",
                     color="0.55" if i == 0 else "k", lw=1, label=f"N = {int(d['n']):,} ({len(x):,} networks)")
            cinfo[f"N{int(d['n'])}"] = dict(samples=int(len(x)), fraction_without_rgb=float((x < 0.05).mean()),
                                            mean_rgb_of_the_rest=float(x[x >= 0.05].mean()) if (x >= 0.05).any() else None,
                                            fraction_between_0p05_and_0p2=float(((x >= 0.05) & (x < 0.2)).mean()),
                                            mean_T=float(d["T"].mean()))
        ins.axvline(J["Delta_ER"], color="#e4572e", ls="--", lw=0.9)
        ins.set_xlabel(r"$n_{RGB}$ at $c^*$", fontsize=7.5)
        ins.set_ylabel("fraction of networks", fontsize=7.5)
        ins.tick_params(labelsize=7)
        ins.legend(fontsize=6.5)
        ins.set_title("Erdős–Rényi at criticality (dashed: jump Δ of the theory)", fontsize=7)
        SUM["fig5a_critical"] = cinfo
    # --- b: phase diagram ---
    ax = axes[1]
    lam = T["pd_lambda"]
    cst = T["pd_cstar"]
    ax.fill_between(lam, cst[:, -1], 200, color="#fdf1cf")
    ax.fill_between(lam, np.maximum(cst[:, 0], 1e-3), cst[:, -1], color="#dfeafa")
    ax.fill_between(lam, 1e-3, np.maximum(cst[:, 0], 1e-3), color="0.85")
    m = cst[:, 0] > 0
    ax.semilogy(lam[m], cst[m, 0], "k--", lw=2, label=r"ordinary percolation, $c_p(\lambda)$ (t = 0)")
    for t in range(1, 11):
        ax.semilogy(lam, cst[:, t], "-.", color="0.35", lw=0.7, label="GCC percolation after t = 1, ..., 10 steps" if t == 1 else None)
    ax.semilogy(lam, cst[:, -1], "k-", lw=2.2, label=r"RGB percolation, $c^*(\lambda)$ (t = ∞)")
    er = J["c_star_t_ER"]
    for val, st in ((J["c_star_ER"], "-"), (er[1], "-."), (er[2], "-."), (er[0], "--")):
        ax.annotate("", xy=(5.0, val), xytext=(5.22, val), arrowprops=dict(arrowstyle="->", lw=1.1, ls=st), annotation_clip=False)
    ax.text(3.9, 30, "RGB phase", fontsize=10)
    ax.text(2.25, 0.75, "Non-RGB-II phase", fontsize=9)
    ax.text(4.0, 0.25, "Non-RGB-I phase", fontsize=9)
    ax.set_xlim(2, 5)
    ax.set_ylim(0.1, 100)
    ax.set_xlabel("λ")
    ax.set_ylabel("c")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_title("b   phase diagram of scale-free networks (arrows: Erdős–Rényi limits for t = ∞, 1, 2, 0)")
    SUM["fig5b"] = dict(lambda_grid=[float(lam[0]), float(lam[-1])],
                        c_star_inf={f"{l:g}": float(v) for l, v in zip(lam, cst[:, -1]) if abs(l * 2 - round(l * 2)) < 1e-9},
                        c_p={f"{l:g}": float(v) for l, v in zip(lam, cst[:, 0]) if abs(l * 2 - round(l * 2)) < 1e-9},
                        ER_limits=dict(t0=er[0], t1=er[1], t2=er[2], tinf=J["c_star_ER"]))
    fig_.suptitle("Fig. 5 - residual giant bicomponent percolation transition and phase diagram")
    fig_.tight_layout()
    fig_.savefig(fig("tian_fig5.png"), dpi=160)
    plt.close(fig_)


# ----------------------------------------------------------------------------- simulations vs theory at finite t
def sim_vs_theory(sims):
    if not sims:
        return
    n, d = sims[0]
    fig_, axes = plt.subplots(2, 4, figsize=(19, 8.4))
    cmap = plt.get_cmap("plasma")
    tshow = (0, 1, 2, 3, 5, 10)
    out = {}
    for j, (name, lam, col, mk, lab) in enumerate(KINDS):
        cs = d[f"{name}_c"]
        cgrid = np.linspace(0.05, cs.max(), 240)
        theo = [th.gapr_dynamics(dist_of(lam, x), t_stop=10) for x in cgrid]
        theo_at = [th.gapr_dynamics(dist_of(lam, x), t_stop=10) for x in cs]

        def at(r, key, t):
            a = r[key]
            if t < len(a):
                return a[t]
            return 0.0 if key == "n_ap" else (r["n_rgb"] if r["T"] == math.inf else 0.0)

        dev = {"n_ap": 0.0, "n_gcc": 0.0}
        for i, t in enumerate(tshow):
            colr = cmap(i / len(tshow))
            for row, key, simkey in ((0, "n_ap", f"{name}_nap_t"), (1, "n_gcc", f"{name}_ngcc_t")):
                ax = axes[row, j]
                ax.plot(cgrid, [at(r, key, t) for r in theo], color=colr, lw=1.1)
                m_, s_ = mean_sem(d[simkey][:, :, t], axis=1)
                ax.errorbar(cs, m_, yerr=s_, fmt="o", ms=2.8, mfc="none", color=colr, lw=0.6, label=f"t = {t}")
                away = np.abs(cs - float(d["cstar"][j])) > 0.1
                dev[key] = max(dev[key], float(np.max(np.abs(m_ - np.array([at(r, key, t) for r in theo_at]))[away])))
        out[name] = dict(max_dev_nap_t=dev["n_ap"], max_dev_ngcc_t=dev["n_gcc"])
        axes[0, j].set_title(f"{lab}:  $n_{{AP}}(t, c)$")
        axes[1, j].set_title(f"{lab}:  $n_{{GCC}}(t, c)$")
        axes[1, j].set_xlabel("c")
        axes[0, j].legend(fontsize=7.5)
        axes[0, j].set_xlim(0, min(cs.max(), 15))
        axes[1, j].set_xlim(0, min(cs.max(), 15))
    fig_.suptitle(f"GAPR after t steps: theory for N = ∞ (lines) versus simulation (symbols, N = {n:,}, {int(d['reps'])} realisations) "
                  "- cf. Supplementary Figs 4-5 of the paper")
    fig_.tight_layout()
    fig_.savefig(fig("tian_sim_vs_theory.png"), dpi=150)
    plt.close(fig_)
    SUM["sim_vs_theory_finite_t"] = dict(N=n, reps=int(d["reps"]), **out)
    # size dependence of the simulated threshold region (if two system sizes are available)
    if len(sims) > 1:
        fig_, axes = plt.subplots(1, 4, figsize=(19, 4.2))
        for ax, (name, lam, col, mk, lab) in zip(axes, KINDS):
            for (nn, dd), ls in zip(sims[:2], ("o-", "s--")):
                cs = dd[f"{name}_c"]
                m_, s_ = mean_sem(dd[f"{name}_nrgb"], axis=1)
                ax.errorbar(cs, m_, yerr=s_, fmt=ls, ms=3, lw=0.8, mfc="none", label=f"N = {nn:,} ({int(dd['reps'])} realisations)")
            cst = float(sims[0][1]["cstar"][KINDS.index((name, lam, col, mk, lab))])
            ax.axvline(cst, color="k", ls=":", lw=0.8)
            ax.set_xlim(cst - 1.0, cst + 1.0)
            ax.set_xlabel("c")
            ax.set_ylabel(r"$n_{RGB}$")
            ax.set_title(f"{lab}: around $c^*$ = {cst:.3f}")
            ax.legend(fontsize=8)
        fig_.suptitle("Finite-size rounding of the discontinuous RGB transition")
        fig_.tight_layout()
        fig_.savefig(fig("tian_rgb_finite_size.png"), dpi=150)
        plt.close(fig_)


# ----------------------------------------------------------------------------- Fig. 2
def figure2():
    path = res("tian_real_networks.csv")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("category", "name"):
                r[k] = float(r[k])
    cats = list(dict.fromkeys(r["category"] for r in rows))
    cmap = plt.get_cmap("tab20")
    marks = "oDs^v<>pP*hX"
    sty = {c: dict(color=cmap(i), marker=marks[i % len(marks)]) for i, c in enumerate(cats)}
    fig_ = plt.figure(figsize=(15, 7.8))
    gs = fig_.add_gridspec(2, 4)
    ax = fig_.add_subplot(gs[:, :2])
    ax.axvspan(0, 0.1, color="#f6dcf2", zorder=0)
    ax.axvspan(0.6, 1.0, color="#d7f1f1", zorder=0)
    for c in cats:
        rs = [r for r in rows if r["category"] == c]
        ax.scatter([r["n_rgb"] for r in rs], [r["n_ap"] for r in rs], s=38, facecolors="none", edgecolors=sty[c]["color"],
                   marker=sty[c]["marker"], linewidths=1.2, label=f"{c} ({len(rs)})")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.005, 0.3)
    ax.set_xlabel(r"$n^{real}_{RGB}$")
    ax.set_ylabel(r"$n^{real}_{AP}$")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"a   {len(rows)} real networks")
    panels = [(gs[0, 2], "n_ap", "n_ap_er", "b   Erdős–Rényi randomisation", 0.4, r"$n_{AP}$"),
              (gs[1, 2], "n_rgb", "n_rgb_er", "c", 1.0, r"$n_{RGB}$"),
              (gs[0, 3], "n_ap", "n_ap_deg", "d   degree-preserving randomisation", 0.4, r"$n_{AP}$"),
              (gs[1, 3], "n_rgb", "n_rgb_deg", "e", 1.0, r"$n_{RGB}$")]
    for spec, real, rand, title, lim, lab in panels:
        ax = fig_.add_subplot(spec)
        if lim == 1.0:
            ax.axvspan(0, 0.1, color="#f6dcf2", zorder=0)
            ax.axvspan(0.6, 1.0, color="#d7f1f1", zorder=0)
        for r in rows:
            ax.errorbar(r[real], r[rand], yerr=r[rand + "_sem"], fmt=sty[r["category"]]["marker"], ms=5, mfc="none",
                        color=sty[r["category"]]["color"], lw=0.8)
        ax.plot([0, lim], [0, lim], "--", color="0.4", lw=0.8)
        ax.set_xlim(-0.01 * lim, lim)
        ax.set_ylim(-0.01 * lim, lim)
        ax.set_xlabel(lab + " (real)")
        ax.set_ylabel(lab + " (randomised)")
        ax.set_title(title)
    fig_.suptitle("Fig. 2 - articulation points and the residual giant bicomponent in real networks and their randomised counterparts")
    fig_.tight_layout()
    fig_.savefig(fig("tian_fig2.png"), dpi=160)
    plt.close(fig_)

    def corr(a, b):
        return float(np.corrcoef([r[a] for r in rows], [r[b] for r in rows])[0, 1])

    def mad(a, b):
        return float(np.mean([abs(r[a] - r[b]) for r in rows]))

    small = [r for r in rows if r["n_rgb"] < 0.1]
    large = [r for r in rows if r["n_rgb"] > 0.6]
    fw = [r for r in rows if r["category"] == "Food web"]
    SUM["fig2"] = dict(
        networks=len(rows), categories={c: sum(r["category"] == c for r in rows) for c in cats},
        rgb_below_0p1=len(small), rgb_above_0p6=len(large), rgb_in_between=len(rows) - len(small) - len(large),
        food_webs=len(fw), food_webs_without_ap=sum(r["n_ap"] == 0 for r in fw),
        power_grid={r["name"]: dict(n_ap=r["n_ap"], n_rgb=r["n_rgb"]) for r in rows if r["category"] == "Power grid"},
        road={r["name"]: dict(n_ap=r["n_ap"], n_rgb=r["n_rgb"]) for r in rows if r["category"] == "Road"},
        pearson_nap_real_vs_er=corr("n_ap", "n_ap_er"), pearson_nap_real_vs_degree_preserving=corr("n_ap", "n_ap_deg"),
        pearson_nrgb_real_vs_er=corr("n_rgb", "n_rgb_er"), pearson_nrgb_real_vs_degree_preserving=corr("n_rgb", "n_rgb_deg"),
        mean_abs_diff_nap_er=mad("n_ap", "n_ap_er"), mean_abs_diff_nap_degree_preserving=mad("n_ap", "n_ap_deg"),
        mean_abs_diff_nrgb_er=mad("n_rgb", "n_rgb_er"), mean_abs_diff_nrgb_degree_preserving=mad("n_rgb", "n_rgb_deg"),
        real_nap_smaller_than_degree_preserving=sum(r["n_ap"] < r["n_ap_deg"] for r in rows),
        real_nrgb_larger_than_degree_preserving=sum(r["n_rgb"] > r["n_rgb_deg"] for r in rows))


def main():
    T = np.load(res("tian_theory.npz"))
    with open(res("tian_theory_summary.json")) as f:
        J = json.load(f)
    J["c_AP_ER"] = J["c_AP_ER"]
    J["n_AP_max_ER"] = J["n_AP_max_ER"]
    sims = load_sims()
    figure3(T, J, sims)
    figure4(T, J, sims)
    figure5(T, J, sims)
    sim_vs_theory(sims)
    figure2()
    SUM["theory"] = {k: v for k, v in J.items()}
    with open(res("tian_summary.json"), "w") as f:
        json.dump(SUM, f, indent=1)
    print(json.dumps({k: v for k, v in SUM.items() if k != "theory"}, indent=1)[:5000])


if __name__ == "__main__":
    main()
