"""Cross-checks of the compiled kernels against slow, obviously-correct
pure-Python reference implementations on many small random graphs.

Run:  python tests/test_kernels.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from netrepro import generators as gen
from netrepro import kernels as K
from netrepro.graphio import csr


def comps(adj, alive):
    seen, out = set(), []
    for s in alive:
        if s in seen:
            continue
        stack, c = [s], {s}
        while stack:
            v = stack.pop()
            for w in adj[v]:
                if w in alive and w not in c:
                    c.add(w)
                    stack.append(w)
        seen |= c
        out.append(c)
    return out


def brute_aps(adj, alive):
    base = len(comps(adj, alive))
    return {v for v in alive if len(comps(adj, alive - {v})) > base}


def brute_gapr(adj, n):
    alive = set(range(n))
    n_ap, gcc, layer = [], [], {}
    t = 0
    while True:
        aps = brute_aps(adj, alive)
        n_ap.append(len(aps))
        gcc.append(max((len(c) for c in comps(adj, alive)), default=0))
        if not aps:
            break
        for v in aps:
            layer[v] = t
        alive -= aps
        t += 1
    return n_ap, gcc, layer


def main():
    rng = np.random.default_rng(1)
    ntest = 0
    for trial in range(400):
        n = int(rng.integers(2, 40))
        mmax = n * (n - 1) // 2
        m = int(rng.integers(0, min(mmax, 3 * n) + 1))
        kind = trial % 3
        if kind == 0 or m == 0:
            s, d = gen.er_gnm(n, m, rng)
        elif kind == 1 and n > 4:
            s, d = gen.barabasi_albert(n, int(rng.integers(1, 3)), rng)
        else:
            s, d = gen.static_model(n, min(2.0 * m / n, (n - 1) / 3), 2.5 + rng.random() * 2, rng)
        assert len(set(zip(np.minimum(s, d).tolist(), np.maximum(s, d).tolist()))) == len(s)
        assert np.all(s != d)
        adj = [set() for _ in range(n)]
        for a, b in zip(s.tolist(), d.tolist()):
            adj[a].add(b)
            adj[b].add(a)
        indptr, indices = csr(n, s, d)
        # --- components / articulation points with a random alive mask ---
        alive = rng.random(n) < 0.8
        aset = set(np.flatnonzero(alive).tolist())
        labels, sizes = K.connected_components(indptr, indices, alive)
        ref = comps(adj, aset)
        assert sorted(sizes.tolist()) == sorted(len(c) for c in ref)
        ap = K.articulation_points(indptr, indices, alive)
        assert set(np.flatnonzero(ap).tolist()) == brute_aps(adj, aset), "AP mismatch"
        # --- GAPR ---
        n_ap, n_apg, gcc, layer = K.gapr(indptr, indices)
        r_ap, r_gcc, r_layer = brute_gapr(adj, n)
        assert n_ap.tolist() == r_ap, (n_ap, r_ap)
        assert gcc.tolist() == r_gcc, (gcc, r_gcc)
        assert {v: int(layer[v]) for v in range(n) if layer[v] >= 0} == r_layer
        # --- removal curve (union-find) vs direct recomputation ---
        k = int(rng.integers(0, n + 1))
        order = rng.permutation(n)[:k].astype(np.int32)
        largest, ncomp, nalive = K.removal_curve(indptr, indices, order)
        for i in range(k + 1):
            cs = comps(adj, set(range(n)) - set(order[:i].tolist()))
            assert largest[i] == max((len(c) for c in cs), default=0)
            assert ncomp[i] == len(cs) and nalive[i] == n - i
        # --- average distance ---
        tot, cnt = K.sum_distances(indptr, indices, alive, np.arange(n, dtype=np.int32), 4)
        rt = rc = 0
        for sidx in aset:
            dist = {sidx: 0}
            q = [sidx]
            for v in q:
                for w in adj[v]:
                    if w in aset and w not in dist:
                        dist[w] = dist[v] + 1
                        q.append(w)
            rt += sum(dist.values())
            rc += len(dist) - 1
        assert (tot, cnt) == (rt, rc)
        # --- recalculated-degree attack order ---
        order = K.adaptive_degree_order(indptr, indices, n, 5)
        deg = {v: len(adj[v]) for v in range(n)}
        for v in order.tolist():
            assert deg[v] == max(deg.values())
            del deg[v]
            for w in adj[v]:
                if w in deg:
                    deg[w] -= 1
        # --- APTA: every removed node is a most destructive AP of the current giant component ---
        order, gsz, rgb = K.apta(indptr, indices, 3)
        cur = max(comps(adj, set(range(n))), key=len) if n else set()
        assert gsz[0] == len(cur)
        cur = None
        full = set(range(n))
        gc_candidates = [c for c in comps(adj, full) if len(c) == gsz[0]]
        ok_any = False
        for start in gc_candidates:
            cur = set(start)
            ok = True
            for i, v in enumerate(order.tolist()):
                if v not in cur:
                    ok = False
                    break
                aps = brute_aps(adj, cur)
                def destr(x):
                    return len(cur) - 1 - max(len(c) for c in comps(adj, cur - {x}))
                best = max(destr(x) for x in aps)
                if v not in aps or destr(v) != best:
                    ok = False
                    break
                pieces = [c for c in comps(adj, cur - {v}) if len(c) == gsz[i + 1]]
                if not pieces:
                    ok = False
                    break
                # follow the piece the kernel kept (ambiguous only for equal sizes)
                nxt = [c for c in pieces if all((w in c) for w in order[i + 1:i + 2].tolist())] or pieces
                cur = nxt[0]
            if ok and (len(cur) <= 2 or not brute_aps(adj, cur)):
                ok_any = True
                break
        assert ok_any, "APTA mismatch"
        ntest += 1
    # degree-preserving randomisation keeps the degree sequence and simplicity
    for _ in range(20):
        n = 300
        s, d = gen.static_model(n, 4.0, 2.6, rng)
        s2, d2 = gen.degree_preserving_randomization(n, s, d, rng)
        assert np.all(s2 != d2)
        assert len(set(zip(np.minimum(s2, d2).tolist(), np.maximum(s2, d2).tolist()))) == len(s)
        assert np.array_equal(np.bincount(np.r_[s, d], minlength=n), np.bincount(np.r_[s2, d2], minlength=n))
        assert set(zip(np.minimum(s, d).tolist(), np.maximum(s, d).tolist())) != \
            set(zip(np.minimum(s2, d2).tolist(), np.maximum(s2, d2).tolist()))
    print(f"all kernel cross-checks passed on {ntest} random graphs")


if __name__ == "__main__":
    main()
