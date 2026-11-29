"""Small statistics helpers."""
from math import comb

import numpy as np


def fisher_exact_two_tailed(a, b, c, d):
    """Two-tailed P value of Fisher's exact test for the 2x2 table [[a, b], [c, d]]:
    sum of the hypergeometric probabilities of all tables with the same
    margins that are at most as probable as the observed one."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    denom = comb(n, c1)
    prob = lambda x: comb(r1, x) * comb(r2, c1 - x) / denom
    p_obs = prob(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return sum(p for p in (prob(x) for x in range(lo, hi + 1)) if p <= p_obs * (1 + 1e-9))


def mean_sem(x, axis=-1):
    x = np.asarray(x, dtype=float)
    k = x.shape[axis]
    m = x.mean(axis)
    s = x.std(axis, ddof=1) / np.sqrt(k) if k > 1 else np.zeros_like(m)
    return m, s
