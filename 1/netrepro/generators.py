"""Random network models and randomisation procedures (own implementations)."""
import numpy as np
from numba import njit


@njit(cache=True)
def _slot(key, mask):
    x = key ^ (key >> 23)
    x = x * 0x2127599BF4325C37          # 64-bit wrap-around multiply
    x = x ^ (x >> 29)
    return x & mask


@njit(cache=True)
def _hash_insert(table, key):
    """Insert into an open-addressing hash set; False if already present."""
    mask = len(table) - 1
    h = _slot(key, mask)
    while table[h] != -1:
        if table[h] == key:
            return False
        h = (h + 1) & mask
    table[h] = key
    return True


@njit(cache=True)
def _table_size(m):
    size = 16
    while size < 2 * m + 2:
        size *= 2
    return size


@njit(cache=True)
def _gnm(n, m, seed):
    np.random.seed(seed)
    table = np.full(_table_size(m), -1, np.int64)
    src = np.empty(m, np.int32)
    dst = np.empty(m, np.int32)
    k = 0
    while k < m:
        u = np.random.randint(0, n)
        v = np.random.randint(0, n)
        if u == v:
            continue
        if u > v:
            u, v = v, u
        if _hash_insert(table, np.int64(u) * n + v):
            src[k] = u
            dst[k] = v
            k += 1
    return src, dst


def er_gnm(n, m, rng):
    """Erdos-Renyi G(n, m): m distinct links chosen uniformly at random
    (sequential sampling, rejecting self-loops and repeated pairs)."""
    m = int(m)
    if m > n * (n - 1) // 2:
        raise ValueError("too many links")
    return _gnm(n, m, int(rng.integers(0, 2**31 - 1)))


@njit(cache=True)
def _alias_tables(w):
    """Walker/Vose alias tables for sampling index i with probability w_i / sum(w)."""
    n = len(w)
    prob = w * (n / w.sum())
    alias = np.arange(n).astype(np.int32)
    small = np.empty(n, np.int32)
    large = np.empty(n, np.int32)
    ns = 0
    nl = 0
    for i in range(n):
        if prob[i] < 1.0:
            small[ns] = i
            ns += 1
        else:
            large[nl] = i
            nl += 1
    while ns > 0 and nl > 0:
        ns -= 1
        s = small[ns]
        l = large[nl - 1]
        alias[s] = l
        prob[l] = prob[l] + prob[s] - 1.0
        if prob[l] < 1.0:
            nl -= 1
            small[ns] = l
            ns += 1
    for i in range(nl):
        prob[large[i]] = 1.0
    for i in range(ns):
        prob[small[i]] = 1.0
    return prob, alias


@njit(cache=True)
def _static(n, m, a, seed):
    np.random.seed(seed)
    w = np.empty(n, np.float64)
    for i in range(n):
        w[i] = (i + 1.0) ** (-a)
    prob, alias = _alias_tables(w)
    table = np.full(_table_size(m), -1, np.int64)
    src = np.empty(m, np.int32)
    dst = np.empty(m, np.int32)
    k = 0
    while k < m:
        u = np.random.randint(0, n)
        if np.random.random() >= prob[u]:
            u = alias[u]
        v = np.random.randint(0, n)
        if np.random.random() >= prob[v]:
            v = alias[v]
        if u == v:
            continue
        if u > v:
            u, v = v, u
        if _hash_insert(table, np.int64(u) * n + v):
            src[k] = u
            dst[k] = v
            k += 1
    return src, dst


def static_model(n, c, lam, rng):
    """Static model of Goh, Kahng & Kim (PRL 87, 278701): node i = 1..n gets the
    weight p_i ~ i^(-a), a = 1/(lam-1); links are added between pairs drawn
    with these weights (no self-loops, no double links) until m = c n / 2
    links exist.  The degree distribution is asymptotically P(k) ~ k^(-lam)."""
    m = int(round(c * n / 2.0))
    return _static(n, m, 1.0 / (lam - 1.0), int(rng.integers(0, 2**31 - 1)))


@njit(cache=True)
def _ba(n, m, seed):
    np.random.seed(seed)
    m0 = m + 1
    nedges = m0 * (m0 - 1) // 2 + (n - m0) * m
    src = np.empty(nedges, np.int32)
    dst = np.empty(nedges, np.int32)
    # every link contributes both end points to `ends`; a uniformly random
    # entry of `ends` is a node chosen with probability proportional to degree
    ends = np.empty(2 * nedges, np.int32)
    ne = 0
    for i in range(m0):
        for j in range(i + 1, m0):
            src[ne] = i
            dst[ne] = j
            ends[2 * ne] = i
            ends[2 * ne + 1] = j
            ne += 1
    chosen = np.empty(m, np.int32)
    for v in range(m0, n):
        k = 0
        while k < m:
            t = ends[np.random.randint(0, 2 * ne)]
            dup = False
            for j in range(k):
                if chosen[j] == t:
                    dup = True
                    break
            if not dup:
                chosen[k] = t
                k += 1
        for j in range(m):
            src[ne] = v
            dst[ne] = chosen[j]
            ends[2 * ne] = v
            ends[2 * ne + 1] = chosen[j]
            ne += 1
    return src, dst


def barabasi_albert(n, m, rng):
    """Scale-free model of Barabasi & Albert (growth + preferential attachment):
    start from a clique of m+1 nodes; every new node attaches to m distinct
    existing nodes chosen with probability proportional to their degree."""
    return _ba(n, m, int(rng.integers(0, 2**31 - 1)))


# --------------------------------------------------------------------------- #
# degree-preserving randomisation (double edge swaps)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _hash_contains(table, key):
    mask = len(table) - 1
    h = _slot(key, mask)
    while table[h] != -1:
        if table[h] == key:
            return True
        h = (h + 1) & mask
    return False


@njit(cache=True)
def _hash_remove(table, key):
    # open addressing with backward-shift deletion
    mask = len(table) - 1
    h = _slot(key, mask)
    while table[h] != key:
        if table[h] == -1:
            return
        h = (h + 1) & mask
    j = h
    while True:
        j = (j + 1) & mask
        if table[j] == -1:
            break
        k = _slot(table[j], mask)
        # can the entry at j move into the hole at h?
        if (j > h and (k <= h or k > j)) or (j < h and (k <= h and k > j)):
            table[h] = table[j]
            h = j
    table[h] = -1


@njit(cache=True)
def _swap_edges(n, src, dst, nswap, seed):
    np.random.seed(seed)
    m = len(src)
    size = 1
    while size < 3 * m:
        size *= 2
    table = np.full(size, -1, np.int64)
    for i in range(m):
        a, b = src[i], dst[i]
        if a > b:
            a, b = b, a
        _hash_insert(table, np.int64(a) * n + b)
    done = 0
    for _ in range(nswap):
        i = np.random.randint(0, m)
        j = np.random.randint(0, m)
        if i == j:
            continue
        a, b = src[i], dst[i]
        c, d = src[j], dst[j]
        if np.random.random() < 0.5:
            c, d = d, c
        # (a,b),(c,d) -> (a,d),(c,b)
        if a == d or c == b or a == c or b == d:
            continue
        k1 = np.int64(min(a, d)) * n + max(a, d)
        k2 = np.int64(min(c, b)) * n + max(c, b)
        if _hash_contains(table, k1) or _hash_contains(table, k2):
            continue
        _hash_remove(table, np.int64(min(a, b)) * n + max(a, b))
        _hash_remove(table, np.int64(min(c, d)) * n + max(c, d))
        _hash_insert(table, k1)
        _hash_insert(table, k2)
        src[i], dst[i] = a, d
        src[j], dst[j] = c, b
        done += 1
    return done


def degree_preserving_randomization(n, src, dst, rng, swaps_per_edge=10):
    """Rewire the links with double edge swaps (a-b, c-d -> a-d, c-b), keeping
    every node degree fixed and never creating self-loops or double links."""
    s = src.astype(np.int32).copy()
    d = dst.astype(np.int32).copy()
    _swap_edges(n, s, d, int(swaps_per_edge * len(s)), int(rng.integers(0, 2**31 - 1)))
    return s, d


def ba_exact_links(n, links, rng):
    """Barabasi-Albert-type growth with a prescribed total number of links
    (used for the small illustration networks of Albert et al., Fig. 1: 130
    nodes and 215 links, i.e. a non-integer number of links per new node).
    Starts from two connected nodes; every new node attaches to one or two
    existing nodes chosen preferentially."""
    extra = links - 1 - (n - 2)                 # new nodes that bring two links
    if not 0 <= extra <= n - 2:
        raise ValueError("links must be between n-1 and 2n-3")
    m_of = np.ones(n - 2, dtype=np.int64)
    m_of[rng.choice(n - 2, size=extra, replace=False)] = 2
    src, dst, ends = [0], [1], [0, 1]
    for i, v in enumerate(range(2, n)):
        targets = set()
        while len(targets) < m_of[i]:
            targets.add(ends[rng.integers(0, len(ends))])
        for t in targets:
            src.append(v)
            dst.append(t)
            ends += [v, t]
    return np.array(src, dtype=np.int32), np.array(dst, dtype=np.int32)
