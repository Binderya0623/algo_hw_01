#!/usr/bin/env python3
"""Tian et al. 2017 - analytical results for infinitely large networks.

Evaluates the GAPR theory (netrepro/theory.py) and stores everything needed
for Figs 3a, 3b (lines), 4a-g, 5a (lines) and 5b in results/tian_theory.npz,
plus the headline numbers in results/tian_theory_summary.json:
    c_AP, c*, the jump Delta of n_RGB, and the critical exponents.

    python scripts/tian_theory.py [--workers 6]
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from netrepro.util import limit_threads, res

limit_threads()
import multiprocessing as mp

import numpy as np

from netrepro import theory as th

LAMS = [4.0, 3.0, 2.5]
TMAX_T = 10


def dist_of(lam, c):
    return th.Poisson(c) if lam is None else th.StaticSF(c, lam)


def t_tilde(n_ap):
    """Characteristic number of steps of the exponential decay n_AP ~ exp(-t/T~),
    from the ratio of successive values deep in the exponential regime."""
    idx = np.flatnonzero(n_ap > 1e-11)
    if len(idx) < 3:
        return np.nan
    t = idx[-1]
    eta = n_ap[t] / n_ap[t - 1]
    return -1.0 / math.log(eta) if 0 < eta < 1 else np.nan


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


# ----------------------------------------------------------------------------- phase diagram
def thresholds_for_lambda(lam):
    """GCC-percolation thresholds c*(t), t = 0..10, and RGB threshold c*(inf)."""
    a = 1.0 / (lam - 1.0)
    cp = (1.0 - 2.0 * a) / (1.0 - a) ** 2 if lam > 3.0 else 0.0     # G1'(1) = 1
    out = [cp]
    lo = max(cp, 1e-3)
    for t in range(1, TMAX_T + 1):
        pred = lambda c, t=t: th.n_gcc_t(th.StaticSF(c, lam), t) > 1e-8
        hi = lo * 1.5 + 0.5
        while not pred(hi):
            hi *= 1.5
        lo = th.bisect(pred, lo, hi, 1e-5)
        out.append(lo)
    pred = lambda c: th.has_rgb(th.StaticSF(c, lam), tol=1e-11)
    hi = lo * 1.5 + 0.5
    while not pred(hi):
        hi *= 1.5
    out.append(th.bisect(pred, lo, hi, 2e-5 * hi))
    return lam, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    S = {}          # arrays
    J = {}          # summary numbers

    # ------------------------------------------------------------------ Fig 3a / 3b / 5a curves
    c3 = np.linspace(0.0, 10.0, 1001)[1:]
    S["c_nap"] = c3
    S["ER_nap"] = np.array([th.n_ap0(th.Poisson(c)) for c in c3])
    S["ER_ngcc0"] = np.array([th.n_gcc0(th.Poisson(c)) for c in c3])
    for lam in LAMS:
        S[f"SF{lam}_nap"] = np.array([th.n_ap0(th.StaticSF(c, lam)) for c in c3])
    c_ap = th.golden_max(lambda c: th.n_ap0(th.Poisson(c)), 1.0, 2.0, 1e-10)
    J["c_AP_ER"] = c_ap
    J["n_AP_max_ER"] = th.n_ap0(th.Poisson(c_ap))
    for lam in LAMS:
        cl = th.golden_max(lambda c: th.n_ap0(th.StaticSF(c, lam)), 0.5, 6.0, 1e-8)
        J[f"c_AP_SF{lam}"] = cl
        J[f"n_AP_max_SF{lam}"] = th.n_ap0(th.StaticSF(cl, lam))
    print("c_AP(ER) = %.6f" % c_ap, flush=True)

    # ------------------------------------------------------------------ critical points
    cstar = th.bisect(lambda c: th.has_rgb(th.Poisson(c)), 3.0, 4.0, 1e-13)
    J["c_star_ER"] = cstar
    J["Delta_ER"] = th.gapr_dynamics(th.Poisson(cstar + 1e-9))["n_rgb"]
    for lam in LAMS:
        cs = th.bisect(lambda c: th.has_rgb(th.StaticSF(c, lam), tol=1e-12), 2.0, 40.0, 1e-6)
        J[f"c_star_SF{lam}"] = cs
        J[f"Delta_SF{lam}"] = th.gapr_dynamics(th.StaticSF(cs + 1e-4, lam))["n_rgb"]
    print("c*(ER) = %.6f, Delta = %.5f  (%.0f s)" % (cstar, J["Delta_ER"], time.time() - t0), flush=True)

    # n_RGB(c) curves (Fig 5a) - dense around each threshold
    for lam in [None] + LAMS:
        name = "ER" if lam is None else f"SF{lam}"
        cs = J[f"c_star_{name}"]
        grid = np.unique(np.concatenate([np.linspace(0.05, 15.0, 300),
                                         cs + np.concatenate([-np.logspace(-6, 0, 25), np.logspace(-6, 0, 60)])]))
        grid = grid[(grid > 0) & (grid <= 15.0)]
        S[f"{name}_c_rgb"] = grid
        S[f"{name}_nrgb"] = np.array([th.gapr_dynamics(dist_of(lam, c), tol=1e-13)["n_rgb"] for c in grid])
        print("n_RGB curve", name, "(%.0f s)" % (time.time() - t0), flush=True)

    # ------------------------------------------------------------------ Fig 4a,b (ER)
    c4 = np.unique(np.concatenate([np.linspace(0.01, 5.0, 500), cstar + np.concatenate(
        [-np.logspace(-7, -0.5, 60), np.logspace(-7, -0.5, 60)])]))
    ngcc_t = np.zeros((len(c4), TMAX_T + 1))
    nrgb = np.zeros(len(c4))
    T = np.full(len(c4), np.nan)
    Tt = np.full(len(c4), np.nan)
    for i, c in enumerate(c4):
        r = th.gapr_dynamics(th.Poisson(c))
        g = r["n_gcc"]
        k = min(len(g), TMAX_T + 1)
        ngcc_t[i, :k] = g[:k]
        if k <= TMAX_T:
            ngcc_t[i, k:] = r["n_rgb"]
        nrgb[i] = r["n_rgb"]
        if r["T"] == math.inf:
            Tt[i] = t_tilde(r["n_ap"])
        else:
            T[i] = r["T"]
    S.update(fig4_c=c4, fig4_ngcc_t=ngcc_t, fig4_nrgb=nrgb, fig4_T=T, fig4_Ttilde=Tt)

    # thresholds c*(t) of the GCC percolation after t steps (ER)
    cst = [1.0]
    for t in range(1, TMAX_T + 1):
        cst.append(th.bisect(lambda c, t=t: th.n_gcc_t(th.Poisson(c), t) > 1e-9, cst[-1], 3.5, 1e-11))
    S["ER_cstar_t"] = np.array(cst)
    J["c_star_t_ER"] = cst

    # ------------------------------------------------------------------ Fig 4c,d scaling
    dl = np.logspace(-4, -2, 21)
    S["scal_delta"] = dl
    S["scal_ngcc_t"] = np.array([[th.n_gcc_t(th.Poisson(cst[t] + x), t) for x in dl] for t in range(1, TMAX_T + 1)])
    S["scal_nrgb"] = np.array([th.gapr_dynamics(th.Poisson(cstar + x))["n_rgb"] - J["Delta_ER"] for x in dl])
    S["scal_T"] = np.array([th.gapr_dynamics(th.Poisson(cstar - x))["T"] for x in dl], dtype=float)
    S["scal_Ttilde"] = np.array([t_tilde(th.gapr_dynamics(th.Poisson(cstar + x))["n_ap"]) for x in dl])
    J["beta_GCC_t"] = [slope(dl[:8], S["scal_ngcc_t"][t][:8]) for t in range(TMAX_T)]
    J["beta_RGB"] = slope(dl[:8], S["scal_nrgb"][:8])
    J["gamma_minus"] = -slope(dl[:8], S["scal_T"][:8])
    J["gamma_plus"] = -slope(dl[:8], S["scal_Ttilde"][:8])

    # ------------------------------------------------------------------ Fig 4e-g temporal behaviour
    offs = np.array([2.0 ** k * 1e-5 for k in (4, 6, 8, 10, 12)])
    S["temp_offsets"] = offs
    tlen = 3001

    def temporal(c):
        r = th.gapr_dynamics(th.Poisson(c), t_stop=tlen - 1, tol=0.0)
        pad = lambda x: np.concatenate([x, np.full(tlen - len(x), np.nan)])[:tlen]
        return pad(r["n_gcc"]), pad(r["n_ap"])

    g, a = temporal(cstar)
    S["temp_crit_ngcc"], S["temp_crit_nap"] = g, a
    tt = np.arange(tlen)
    sel = (tt >= 300) & (tt <= 2500) & np.isfinite(a) & (a > 0)
    J["z_exponent"] = -slope(tt[sel], a[sel])
    S["temp_sub_ngcc"], S["temp_sub_nap"] = map(np.array, zip(*[temporal(cstar - o) for o in offs]))
    S["temp_sup_ngcc"], S["temp_sup_nap"] = map(np.array, zip(*[temporal(cstar + o) for o in offs]))
    print("Fig 4 data done (%.0f s)" % (time.time() - t0), flush=True)

    # ------------------------------------------------------------------ Fig 5b phase diagram
    lam_grid = np.round(np.concatenate([np.arange(2.05, 3.0, 0.05), np.arange(3.0, 5.001, 0.1)]), 3)
    with mp.Pool(args.workers) as pool:
        resl = dict(pool.imap_unordered(thresholds_for_lambda, lam_grid.tolist()))
    S["pd_lambda"] = lam_grid
    S["pd_cstar"] = np.array([resl[l] for l in lam_grid.tolist()])      # columns: t = 0..10, inf
    print("phase diagram done (%.0f s)" % (time.time() - t0), flush=True)

    np.savez_compressed(res("tian_theory.npz"), **S)
    with open(res("tian_theory_summary.json"), "w") as f:
        json.dump(J, f, indent=1)
    print(json.dumps({k: v for k, v in J.items() if not isinstance(v, list)}, indent=1))
    print("exponent beta of GCC percolation after t = 1..10 steps:", np.round(J["beta_GCC_t"], 3))


if __name__ == "__main__":
    main()
