"""Checks of the analytical framework (netrepro/theory.py):
  * the generalised exponential integral against an independent formula,
  * the constants quoted in the paper (c_AP = 1.41868..., c* = 3.39807...),
  * the theory against a direct simulation of GAPR on one large random network.

Run:  python tests/test_theory.py
"""
import math
import os
import sys

import numpy as np
from scipy import special

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from netrepro import generators as gen
from netrepro import kernels as K
from netrepro import theory as th
from netrepro.graphio import csr


def expint_reference(n, z):
    """E_n(z) = z^(nu-1) Gamma(1-nu, z) for the fractional part nu of n, then the
    recurrence E_{m+1}(z) = (exp(-z) - z E_m(z)) / m  (scipy special functions)."""
    k = math.floor(n)
    nu = n - k
    if nu < 1e-12:
        return float(special.expn(int(round(n)), z))
    val = z ** (nu - 1) * special.gammaincc(1 - nu, z) * special.gamma(1 - nu)
    m = nu
    for _ in range(k):
        val = (math.exp(-z) - z * val) / m
        m += 1
    return val


def main():
    worst = 0.0
    for n in (0.2, 0.5, 1.0, 1.02, 1.5, 1.7, 2.0, 2.5, 2.98, 3.0, 3.3, 4.0):
        for z in (1e-6, 0.01, 0.5, 0.999, 1.0, 1.001, 3.0, 20.0, 80.0):
            worst = max(worst, abs(th.expint(n, z) / expint_reference(n, z) - 1))
    assert worst < 1e-8, worst
    print(f"E_n(z): largest relative deviation from the reference {worst:.1e}")

    for lam in (2.5, 3.0, 4.0):
        d = th.StaticSF(4.0, lam)
        assert abs(d.G0(1.0) - 1) < 1e-12 and abs(d.G1(1.0) - 1) < 1e-12
        h = 1e-6
        assert abs((d.G0(0.7 + h) - d.G0(0.7 - h)) / (2 * h) / d.c - d.G1(0.7)) < 1e-7      # G1 = G0' / c
        assert abs((d.G1(0.4 + h) - d.G1(0.4 - h)) / (2 * h) - d.dG1(0.4)) < 1e-7

    c_ap = th.golden_max(lambda c: th.n_ap0(th.Poisson(c)), 1.0, 2.0, 1e-10)
    c_star = th.bisect(lambda c: th.has_rgb(th.Poisson(c)), 3.0, 4.0, 1e-9)
    print(f"c_AP = {c_ap:.6f} (paper: 1.41868...),  c* = {c_star:.6f} (paper: 3.39807...)")
    assert abs(c_ap - 1.41868) < 1e-5 and abs(c_star - 3.39807) < 1e-5

    rng = np.random.default_rng(3)
    n = 400_000
    for lam, c in ((None, 2.0), (None, 3.0), (None, 5.0), (3.0, 4.0), (3.0, 7.0), (4.0, 6.0)):
        s, d = gen.er_gnm(n, int(c * n / 2), rng) if lam is None else gen.static_model(n, c, lam, rng)
        n_ap, _, gcc, _ = K.gapr(*csr(n, s, d))
        r = th.gapr_dynamics(th.Poisson(c) if lam is None else th.StaticSF(c, lam))
        name = "ER" if lam is None else f"SF(lambda={lam})"
        k = min(len(n_ap), len(r["n_ap"]), 6)
        dev_ap = np.max(np.abs(n_ap[:k] / n - r["n_ap"][:k]))
        dev_gc = np.max(np.abs(gcc[:k] / n - r["n_gcc"][:k]))
        print(f"{name:16s} c = {c}: n_AP(0) sim {n_ap[0] / n:.5f} theory {r['n_ap'][0]:.5f};  n_RGB sim {gcc[-1] / n:.5f} "
              f"theory {r['n_rgb']:.5f};  max deviation over t < {k}: n_AP {dev_ap:.1e}, n_GCC {dev_gc:.1e}")
        assert dev_ap < 5e-3 and dev_gc < 8e-3 and abs(gcc[-1] / n - r["n_rgb"]) < 8e-3
    print("theory checks passed")


if __name__ == "__main__":
    main()
