"""Analytical framework of Tian, Bashan, Shi & Liu (Nat. Commun. 8, 14223) for
the greedy articulation-point removal (GAPR) process on infinitely large
uncorrelated random networks with a prescribed degree distribution P(k).

Notation (Methods section of the paper, Appendix B of arXiv:1609.00094):
    G0(x) = sum_k P(k) x^k            generating function of P(k)
    G1(x) = sum_k Q(k) x^(k-1)        Q(k) = k P(k) / c  (excess degree)
    alpha_t  probability that the end node of a random link first falls into a
             finite component at GAPR step t
    beta_t   probability that it is an articulation point of the giant
             component at step t (and is therefore removed at step t)
With A_t = sum_{tau<=t} alpha_tau and B_t = sum_{tau<=t} beta_tau (A_-1=B_-1=B_-2=0):
    alpha_0 = G1(alpha_0)
    alpha_t = G1(alpha_t + B_{t-1}) - G1(B_{t-2})                                   (t > 0)
    beta_t  = G1(1 - A_{t-1}) - G1(1 - A_t) - G1(alpha_t + B_{t-1}) + G1(B_{t-1})
    n_AP(t)  = G0(1 - A_{t-1}) - G0(1 - A_t) - c alpha_t G1(B_{t-1})
    n_GCC(t) = G0(1 - A_{t-1}) - G0(alpha_t + B_{t-1})
               - [t > 0] c (1 - A_t - B_{t-1}) G1(B_{t-2})
    n_RGB    = lim_{t->inf} n_GCC(t)
"""
import math

import numpy as np
from numba import njit


# --------------------------------------------------------------------------- #
# generating functions (compiled)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def expint(n, z):
    """Generalised exponential integral E_n(z) = int_1^inf exp(-z y) y^(-n) dy
    for real order n > 0 and z >= 0 (own implementation: power series for
    z <= 1, modified-Lentz continued fraction for z > 1)."""
    if z <= 0.0:
        return 1.0 / (n - 1.0) if n > 1.0 else np.inf
    if z > 1.0:
        tiny = 1e-300
        b = z + n
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in range(1, 10000):
            an = -i * (n - 1.0 + i)
            b += 2.0
            d = 1.0 / (an * d + b)
            c = b + an / c
            delta = c * d
            h *= delta
            if abs(delta - 1.0) < 1e-16:
                break
        return h * math.exp(-z)
    ni = int(round(n))
    if abs(n - ni) < 1e-12:
        # integer order:  E_n(z) = (-z)^(n-1)/(n-1)! [psi(n) - ln z] - sum_{k != n-1} (-z)^k / ((k-n+1) k!)
        if ni == 0:
            return math.exp(-z) / z
        psi = -0.5772156649015329
        fact = 1.0
        for k in range(1, ni):
            psi += 1.0 / k
            fact *= k
        total = (-z) ** (ni - 1) / fact * (psi - math.log(z))
        term = 1.0
        for k in range(0, 200):
            if k > 0:
                term *= -z / k
            if k != ni - 1:
                total -= term / (k - ni + 1.0)
            if k > ni and abs(term) < 1e-18:
                break
        return total
    # non-integer order:  E_n(z) = Gamma(1-n) z^(n-1) - sum_k (-z)^k / (k! (k+1-n))
    total = math.gamma(1.0 - n) * z ** (n - 1.0)
    term = 1.0
    for k in range(0, 200):
        if k > 0:
            term *= -z / k
        total -= term / (k + 1.0 - n)
        if abs(term) < 1e-18:
            break
    return total


# kind 0: Poisson (Erdos-Renyi);  kind 1: static-model scale-free with a = 1/(lam-1)
@njit(cache=True)
def _G0(kind, c, a, x):
    if kind == 0:
        return math.exp(c * (x - 1.0))
    return expint(1.0 + 1.0 / a, c * (1.0 - a) * (1.0 - x)) / a


@njit(cache=True)
def _G1(kind, c, a, x):
    if kind == 0:
        return math.exp(c * (x - 1.0))
    return (1.0 - a) / a * expint(1.0 / a, c * (1.0 - a) * (1.0 - x))


@njit(cache=True)
def _dG1(kind, c, a, x):
    if kind == 0:
        return c * math.exp(c * (x - 1.0))
    s = c * (1.0 - a)
    return (1.0 - a) / a * s * expint(1.0 / a - 1.0, s * (1.0 - x))


class Poisson:
    """Erdos-Renyi network with mean degree c:  G0(x) = G1(x) = exp(c (x - 1))."""
    kind = 0

    def __init__(self, c):
        self.c = float(c)
        self.a = 0.0

    def G0(self, x):
        return _G0(self.kind, self.c, self.a, x)

    def G1(self, x):
        return _G1(self.kind, self.c, self.a, x)

    def dG1(self, x):
        return _dG1(self.kind, self.c, self.a, x)


class StaticSF(Poisson):
    """Static-model scale-free network (Goh et al.) with mean degree c and
    degree exponent lam:  P(k) ~ k^(-lam);  a = 1 / (lam - 1),
        G0(x) = (1/a) E_{1+1/a}[c (1-a)(1-x)],
        G1(x) = ((1-a)/a) E_{1/a}[c (1-a)(1-x)]."""
    kind = 1

    def __init__(self, c, lam):
        self.c = float(c)
        self.lam = float(lam)
        self.a = 1.0 / (lam - 1.0)


# --------------------------------------------------------------------------- #
# GAPR dynamics
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _smallest_root(kind, c, a, b1, g1b2, upper):
    """Smallest solution x >= 0 of  x = G1(x + b1) - g1b2.

    F(x) = x - G1(x + b1) + g1b2 is concave with F(0) <= 0, so Newton's method
    started at 0 increases monotonically towards the smallest root; a plain
    fixed-point iteration is used as a fall-back."""
    x = 0.0
    newton_ok = True
    for _ in range(500):
        f = x - _G1(kind, c, a, x + b1) + g1b2
        if f >= -1e-17:
            return max(x, 0.0)
        fp = 1.0 - _dG1(kind, c, a, x + b1)
        if not (fp > 1e-9):
            newton_ok = False
            break
        xn = x - f / fp
        if not (xn > x) or xn > upper:
            newton_ok = False
            break
        x = xn
    if newton_ok:
        return x
    for _ in range(2_000_000):
        xn = _G1(kind, c, a, x + b1) - g1b2
        if xn > upper:
            return upper
        if abs(xn - x) < 1e-16:
            return xn
        x = xn
    return x


@njit(cache=True)
def _dynamics(kind, c, a, tmax, tol, t_stop):
    alpha = []
    beta = []
    n_ap = []
    n_gcc = []
    A_prev = 0.0      # A_{t-1}
    B_prev = 0.0      # B_{t-1}
    B_prev2 = 0.0     # B_{t-2}
    finite_T = -1
    t = 0
    while True:
        upper = max(1.0 - A_prev - B_prev, 0.0)
        g1_b2 = _G1(kind, c, a, B_prev2) if t > 0 else 0.0
        a_t = _smallest_root(kind, c, a, B_prev, g1_b2, upper)
        A_t = A_prev + a_t
        b_t = (_G1(kind, c, a, 1.0 - A_prev) - _G1(kind, c, a, 1.0 - A_t)
               - _G1(kind, c, a, a_t + B_prev) + _G1(kind, c, a, B_prev))
        b_t = min(max(b_t, 0.0), max(1.0 - A_t - B_prev, 0.0))
        nap = _G0(kind, c, a, 1.0 - A_prev) - _G0(kind, c, a, 1.0 - A_t) - c * a_t * _G1(kind, c, a, B_prev)
        ngcc = _G0(kind, c, a, 1.0 - A_prev) - _G0(kind, c, a, a_t + B_prev)
        if t > 0:
            ngcc -= c * (1.0 - A_t - B_prev) * g1_b2
        alpha.append(a_t)
        beta.append(b_t)
        n_ap.append(max(nap, 0.0))
        n_gcc.append(max(ngcc, 0.0))
        if nap < tol and b_t < tol:
            if ngcc < 1e-9:           # network completely decomposed: finite T
                finite_T = t
            break
        if (t_stop >= 0 and t >= t_stop) or t >= tmax:
            break
        B_prev2 = B_prev
        B_prev = B_prev + b_t
        A_prev = A_t
        t += 1
    return np.array(alpha), np.array(beta), np.array(n_ap), np.array(n_gcc), finite_T


def gapr_dynamics(dist, tmax=1_000_000, tol=1e-15, t_stop=None):
    """Iterate the GAPR equations.

    Returns a dict with the arrays alpha[t], beta[t], n_ap[t], n_gcc[t]
    (t = 0 .. number of iterated steps) and
        T       number of GAPR steps needed until no AP is left
                (math.inf if the process has not terminated, i.e. an RGB exists)
        n_rgb   relative size of the residual giant bicomponent
    The iteration stops when the fraction of APs has dropped below ``tol``
    (or after ``t_stop`` steps if given).
    """
    alpha, beta, n_ap, n_gcc, fT = _dynamics(dist.kind, dist.c, dist.a, tmax, tol,
                                             -1 if t_stop is None else int(t_stop))
    T = math.inf if fT < 0 else int(fT)
    return dict(alpha=alpha, beta=beta, n_ap=n_ap, n_gcc=n_gcc, T=T,
                n_rgb=float(n_gcc[-1]) if T == math.inf else 0.0)


def n_ap0(dist):
    """Fraction of articulation points of the original network (t = 0)."""
    a0 = _smallest_root(dist.kind, dist.c, dist.a, 0.0, 0.0, 1.0)
    return 1.0 - dist.G0(1.0 - a0) - dist.c * a0 * dist.G1(0.0)


def n_gcc0(dist):
    a0 = _smallest_root(dist.kind, dist.c, dist.a, 0.0, 0.0, 1.0)
    return 1.0 - dist.G0(a0)


def n_gcc_t(dist, t):
    """Relative size of the giant component after t GAPR steps."""
    res = gapr_dynamics(dist, t_stop=t)
    return res["n_gcc"][t] if len(res["n_gcc"]) > t else res["n_gcc"][-1] * (res["T"] == math.inf)


def has_rgb(dist, **kw):
    return gapr_dynamics(dist, **kw)["T"] == math.inf


def bisect(pred, lo, hi, tol=1e-7):
    """Smallest c in [lo, hi] with pred(c) true (pred monotone: False ... True)."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def golden_max(f, lo, hi, tol=1e-9):
    """Location of the maximum of a unimodal function on [lo, hi]."""
    g = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    while hi - lo > tol:
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
    return 0.5 * (lo + hi)
