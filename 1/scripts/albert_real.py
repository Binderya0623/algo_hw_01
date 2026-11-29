#!/usr/bin/env python3
"""Albert, Jeong & Barabasi 2000 - error and attack tolerance of the Internet
and of the World-Wide Web (data for Figs 2b, 2c, 3c, 3d).

Internet  inter-domain (AS) map of 15 Nov 1999 from the NLANR/route-views
          archive (SNAP 'as-733'): 6,209 nodes, as in the paper.
WWW       nd.edu sample of Albert, Jeong & Barabasi (SNAP 'web-NotreDame'):
          325,729 documents, directed links.  The diameter is the average
          directed shortest-path length over connected pairs (estimated from
          BFS trees rooted at a random sample of documents); attacks remove
          the documents in decreasing order of their number of outgoing links;
          clusters are weakly connected components.

    python scripts/albert_real.py
Output: results/albert_real.npz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

from netrepro import kernels as K
from netrepro.graphio import csr, read_as733, read_snap, simplify
from netrepro.util import res


def frag_curve(indptr, indices, order, n, kmax):
    largest, ncomp, nalive = K.removal_curve(indptr, indices, order[:kmax])
    S = largest / n
    with np.errstate(divide="ignore", invalid="ignore"):
        s_avg = np.where(ncomp > 1, (nalive - largest) / np.maximum(ncomp - 1, 1), np.nan)
    return S, s_avg


def diameter_curve(indptr, indices, order, n, fgrid, nsources, rng):
    alive = np.ones(n, np.bool_)
    done = 0
    out = np.zeros(len(fgrid))
    for j, f in enumerate(fgrid):
        k = int(round(f * n))
        alive[order[done:k]] = False
        done = k
        if nsources >= n:
            src = np.arange(n, dtype=np.int32)
        else:
            src = rng.choice(np.flatnonzero(alive), size=nsources, replace=False).astype(np.int32)
        tot, cnt = K.sum_distances(indptr, indices, alive, src, 64)
        out[j] = tot / cnt
    return out


def degree_order(deg, rng):
    return np.lexsort((rng.random(len(deg)), -deg)).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20, help="random orders averaged for the failure curves")
    ap.add_argument("--www-sources", type=int, default=2000)
    ap.add_argument("--www-reps", type=int, default=5)
    ap.add_argument("--only-ktot", action="store_true",
                    help="only the WWW attack in decreasing order of the total degree (k_in + k_out); "
                         "written to results/albert_real_ktot.npz")
    args = ap.parse_args()
    rng = np.random.default_rng(20000727)
    save = {}
    t0 = time.time()
    if args.only_ktot:
        www(args, rng, {}, t0, only_ktot=True)
        return

    # ------------------------------------------------------------------ Internet
    name, u, v = min(((nm, a, b) for nm, a, b in read_as733()),
                     key=lambda x: abs(len(np.unique(np.r_[x[1], x[2]])) - 6209))
    n, s, d, _ = simplify(u, v)
    indptr, indices = csr(n, s, d)
    deg = np.diff(indptr)
    print(f"Internet: {name}  N={n}  L={len(s)}  <k>={2 * len(s) / n:.2f}", flush=True)
    fd = np.round(np.linspace(0, 0.025, 26), 4)
    kmax = n
    save.update(inet_name=name, inet_n=n, inet_links=len(s), inet_f_diam=fd, inet_f_frag=np.arange(kmax + 1) / n)
    dF, SF, sF = [], [], []
    for _ in range(args.reps):
        order = rng.permutation(n).astype(np.int32)
        dF.append(diameter_curve(indptr, indices, order, n, fd, n, rng))
        S, sa = frag_curve(indptr, indices, order, n, kmax)
        SF.append(S)
        sF.append(sa)
    save.update(inet_d_failure=np.array(dF), inet_S_failure=np.array(SF), inet_s_failure=np.array(sF))
    dA, SA, sA = [], [], []
    for _ in range(args.reps):                       # ties between equal degrees are broken at random
        order = degree_order(deg, rng)
        dA.append(diameter_curve(indptr, indices, order, n, fd, n, rng))
        S, sa = frag_curve(indptr, indices, order, n, kmax)
        SA.append(S)
        sA.append(sa)
    save.update(inet_d_attack=np.array(dA), inet_S_attack=np.array(SA), inet_s_attack=np.array(sA))
    order = K.adaptive_degree_order(indptr, indices, n, 7)
    S, sa = frag_curve(indptr, indices, order, n, kmax)
    save.update(inet_d_attack_r=diameter_curve(indptr, indices, order, n, fd, n, rng), inet_S_attack_r=S, inet_s_attack_r=sa)
    print(f"Internet done ({time.time() - t0:.0f} s)", flush=True)

    www(args, rng, save, t0)
    np.savez_compressed(res("albert_real.npz"), **save)
    print("saved", res("albert_real.npz"))


def www(args, rng, save, t0, only_ktot=False):
    # ------------------------------------------------------------------ WWW
    u, v = read_snap("web-NotreDame")
    ids, inv = np.unique(np.r_[u, v], return_inverse=True)
    n = len(ids)
    u, v = inv[: len(u)], inv[len(u):]
    keep = u != v
    arcs = np.unique(u[keep].astype(np.int64) * n + v[keep])
    au, av = (arcs // n).astype(np.int32), (arcs % n).astype(np.int32)
    out_ptr, out_idx = csr(n, au, av, undirected=False)          # directed: out-links only
    _, us, ud, _ = simplify(u, v)
    und_ptr, und_idx = csr(n, us, ud)                             # undirected version for the clusters
    kout = np.diff(out_ptr)
    print(f"WWW: N={n}  directed links={len(u)} (distinct, no self-links: {len(arcs)})  "
          f"<k_out>={len(u) / n:.2f}", flush=True)
    fd = np.round(np.linspace(0, 0.02, 21), 4)
    kmax = int(0.2 * n)
    save.update(www_n=n, www_links=len(u), www_arcs=len(arcs), www_f_diam=fd, www_f_frag=np.arange(kmax + 1) / n)
    if only_ktot:
        # variant: attack in decreasing order of the total number of links of a document
        ktot = np.diff(und_ptr)
        dA, SA, sA = [], [], []
        for _ in range(args.www_reps):
            order = degree_order(ktot, rng)
            dA.append(diameter_curve(out_ptr, out_idx, order, n, fd, args.www_sources, rng))
            S, sa = frag_curve(und_ptr, und_idx, order, n, kmax)
            SA.append(S)
            sA.append(sa)
        save.update(www_d_attack_ktot=np.array(dA), www_S_attack_ktot=np.array(SA), www_s_attack_ktot=np.array(sA))
        np.savez_compressed(res("albert_real_ktot.npz"), **save)
        print(f"saved {res('albert_real_ktot.npz')} ({time.time() - t0:.0f} s)")
        return
    dF, SF, sF = [], [], []
    for _ in range(args.www_reps):
        order = rng.permutation(n).astype(np.int32)
        dF.append(diameter_curve(out_ptr, out_idx, order, n, fd, args.www_sources, rng))
        S, sa = frag_curve(und_ptr, und_idx, order, n, kmax)
        SF.append(S)
        sF.append(sa)
    save.update(www_d_failure=np.array(dF), www_S_failure=np.array(SF), www_s_failure=np.array(sF))
    dA, SA, sA = [], [], []
    for _ in range(args.www_reps):
        order = degree_order(kout, rng)
        dA.append(diameter_curve(out_ptr, out_idx, order, n, fd, args.www_sources, rng))
        S, sa = frag_curve(und_ptr, und_idx, order, n, kmax)
        SA.append(S)
        sA.append(sa)
    save.update(www_d_attack=np.array(dA), www_S_attack=np.array(SA), www_s_attack=np.array(sA))
    print(f"WWW done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
