"""Compiled graph kernels (own implementations, numba-jitted plain Python).

Graphs are stored in CSR form: the neighbours of node v are
``indices[indptr[v]:indptr[v+1]]``.  Undirected graphs store both directions.
Node removal is expressed with a boolean ``alive`` mask so that the CSR arrays
never have to be rebuilt.
"""
import numpy as np
from numba import njit, prange


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #
@njit(cache=True)
def build_csr(n, src, dst, undirected=True):
    """CSR adjacency from an edge list (each undirected edge listed once)."""
    m = len(src)
    deg = np.zeros(n + 1, np.int64)
    for i in range(m):
        deg[src[i] + 1] += 1
        if undirected:
            deg[dst[i] + 1] += 1
    indptr = np.cumsum(deg)
    pos = indptr[:-1].copy()
    indices = np.empty(indptr[n], np.int32)
    for i in range(m):
        u, v = src[i], dst[i]
        indices[pos[u]] = v
        pos[u] += 1
        if undirected:
            indices[pos[v]] = u
            pos[v] += 1
    return indptr, indices


# --------------------------------------------------------------------------- #
# connected components (BFS) and shortest paths
# --------------------------------------------------------------------------- #
@njit(cache=True)
def connected_components(indptr, indices, alive):
    """Label the connected components of the alive subgraph.

    Returns (labels, sizes); labels[v] = -1 for removed nodes.
    """
    n = len(indptr) - 1
    labels = np.full(n, -1, np.int32)
    queue = np.empty(n, np.int32)
    sizes = np.empty(n, np.int64)
    ncomp = 0
    for s in range(n):
        if not alive[s] or labels[s] != -1:
            continue
        head = 0
        tail = 1
        queue[0] = s
        labels[s] = ncomp
        while head < tail:
            v = queue[head]
            head += 1
            for e in range(indptr[v], indptr[v + 1]):
                w = indices[e]
                if alive[w] and labels[w] == -1:
                    labels[w] = ncomp
                    queue[tail] = w
                    tail += 1
        sizes[ncomp] = tail
        ncomp += 1
    return labels, sizes[:ncomp].copy()


@njit(cache=True, parallel=True)
def sum_distances(indptr, indices, alive, sources, nchunks=64):
    """BFS from every node in ``sources``.

    Returns (sum of all finite distances, number of ordered reachable pairs
    (s, v), v != s).  Their ratio is the average shortest-path length, i.e.
    the "diameter" d of Albert et al.
    """
    n = len(indptr) - 1
    ns = len(sources)
    tot = np.zeros(nchunks, np.float64)
    cnt = np.zeros(nchunks, np.float64)
    for c in prange(nchunks):
        lo = (ns * c) // nchunks
        hi = (ns * (c + 1)) // nchunks
        if hi <= lo:
            continue
        dist = np.full(n, -1, np.int32)
        queue = np.empty(n, np.int32)
        for i in range(lo, hi):
            s = sources[i]
            if not alive[s]:
                continue
            head = 0
            tail = 1
            queue[0] = s
            dist[s] = 0
            acc = 0
            while head < tail:
                v = queue[head]
                head += 1
                dv = dist[v]
                acc += dv
                for e in range(indptr[v], indptr[v + 1]):
                    w = indices[e]
                    if alive[w] and dist[w] == -1:
                        dist[w] = dv + 1
                        queue[tail] = w
                        tail += 1
            tot[c] += acc
            cnt[c] += tail - 1
            for j in range(tail):
                dist[queue[j]] = -1
    return tot.sum(), cnt.sum()


# --------------------------------------------------------------------------- #
# percolation curves by reverse union-find (Newman-Ziff)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def removal_curve(indptr, indices, order):
    """Cluster statistics while the nodes in ``order`` are removed one by one.

    Entry i of the returned arrays describes the network after the first i
    nodes of ``order`` have been removed:
        largest[i]  size of the largest cluster
        ncomp[i]    number of clusters
        nalive[i]   number of remaining nodes
    The curve is computed exactly, in almost linear total time, by adding the
    nodes back in reverse order with a union-find structure.
    """
    n = len(indptr) - 1
    k = len(order)
    present = np.ones(n, np.bool_)
    for i in range(k):
        present[order[i]] = False
    parent = np.arange(n).astype(np.int32)
    size = np.ones(n, np.int64)
    largest = np.zeros(k + 1, np.int64)
    ncomp = np.zeros(k + 1, np.int64)
    nalive = np.zeros(k + 1, np.int64)
    comps = 0
    big = 0
    alive_cnt = 0
    # nodes that are never removed
    for v in range(n):
        if present[v]:
            comps += 1
            alive_cnt += 1
            if big < 1:
                big = 1
    for v in range(n):
        if not present[v]:
            continue
        for e in range(indptr[v], indptr[v + 1]):
            w = indices[e]
            if w < v and present[w]:
                a = _find(parent, v)
                b = _find(parent, w)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    comps -= 1
                    if size[a] > big:
                        big = size[a]
    largest[k] = big
    ncomp[k] = comps
    nalive[k] = alive_cnt
    for i in range(k - 1, -1, -1):
        v = order[i]
        present[v] = True
        comps += 1
        alive_cnt += 1
        if big < 1:
            big = 1
        for e in range(indptr[v], indptr[v + 1]):
            w = indices[e]
            if present[w] and w != v:
                a = _find(parent, v)
                b = _find(parent, w)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    comps -= 1
                    if size[a] > big:
                        big = size[a]
        largest[i] = big
        ncomp[i] = comps
        nalive[i] = alive_cnt
    return largest, ncomp, nalive


@njit(cache=True)
def adaptive_degree_order(indptr, indices, nremove, seed):
    """Removal order of the 'recalculated degree' attack: always remove the node
    that currently has the largest degree (ties broken at random)."""
    np.random.seed(seed)
    n = len(indptr) - 1
    deg = np.empty(n, np.int64)
    maxdeg = 0
    for v in range(n):
        deg[v] = indptr[v + 1] - indptr[v]
        if deg[v] > maxdeg:
            maxdeg = deg[v]
    # bucket queue: nodes grouped by current degree (doubly linked lists)
    head = np.full(maxdeg + 1, -1, np.int64)
    nxt = np.full(n, -1, np.int64)
    prv = np.full(n, -1, np.int64)
    perm = np.random.permutation(n)
    for i in range(n):
        v = perm[i]
        d = deg[v]
        nxt[v] = head[d]
        if head[d] != -1:
            prv[head[d]] = v
        head[d] = v
    alive = np.ones(n, np.bool_)
    order = np.empty(nremove, np.int32)
    cur = maxdeg
    for i in range(nremove):
        while cur > 0 and head[cur] == -1:
            cur -= 1
        v = head[cur]
        # unlink v
        head[cur] = nxt[v]
        if nxt[v] != -1:
            prv[nxt[v]] = -1
        alive[v] = False
        order[i] = v
        for e in range(indptr[v], indptr[v + 1]):
            w = indices[e]
            if not alive[w]:
                continue
            d = deg[w]
            # unlink w from bucket d
            if prv[w] != -1:
                nxt[prv[w]] = nxt[w]
            else:
                head[d] = nxt[w]
            if nxt[w] != -1:
                prv[nxt[w]] = prv[w]
            d -= 1
            deg[w] = d
            prv[w] = -1
            nxt[w] = head[d]
            if head[d] != -1:
                prv[head[d]] = w
            head[d] = w
    return order


# --------------------------------------------------------------------------- #
# articulation points (Tarjan's lowpoint DFS, iterative)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def articulation_points(indptr, indices, alive):
    """Boolean mask of the articulation points of the alive subgraph.

    Linear-time depth-first search (Hopcroft & Tarjan 1973): a non-root node p
    is an articulation point iff it has a DFS child v with low[v] >= disc[p];
    a DFS root is one iff it has at least two DFS children.  The graph must be
    simple (no self-loops / parallel edges).
    """
    n = len(indptr) - 1
    disc = np.full(n, -1, np.int32)
    low = np.zeros(n, np.int32)
    parent = np.full(n, -1, np.int32)
    it = np.zeros(n, np.int64)
    stack = np.empty(n, np.int32)
    is_ap = np.zeros(n, np.bool_)
    timer = 0
    for r in range(n):
        if not alive[r] or disc[r] != -1:
            continue
        sp = 0
        stack[0] = r
        disc[r] = timer
        low[r] = timer
        timer += 1
        it[r] = indptr[r]
        root_children = 0
        while sp >= 0:
            v = stack[sp]
            if it[v] < indptr[v + 1]:
                w = indices[it[v]]
                it[v] += 1
                if not alive[w]:
                    continue
                if disc[w] == -1:
                    parent[w] = v
                    disc[w] = timer
                    low[w] = timer
                    timer += 1
                    it[w] = indptr[w]
                    sp += 1
                    stack[sp] = w
                    if v == r:
                        root_children += 1
                elif w != parent[v] and disc[w] < low[v]:
                    low[v] = disc[w]
            else:
                sp -= 1
                if sp >= 0:
                    p = stack[sp]
                    if low[v] < low[p]:
                        low[p] = low[v]
                    if p != r and low[v] >= disc[p]:
                        is_ap[p] = True
        if root_children >= 2:
            is_ap[r] = True
    return is_ap


# --------------------------------------------------------------------------- #
# greedy articulation points removal (GAPR)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def gapr(indptr, indices, max_steps=-1):
    """Greedy articulation-point removal of Tian et al.

    At every step all articulation points of the current network are removed
    simultaneously; this is repeated until no articulation point is left.

    Returns
    -------
    n_ap      : n_ap[t]  = number of APs in the network at step t
    n_ap_gcc  : number of those APs that lie in the largest component
    gcc       : gcc[t]   = size of the largest connected component at step t
                (before the APs of step t are removed)
    layer     : layer[v] = step at which node v was removed as an AP, -1 if it
                survived.  The last entry of the three arrays (n_ap = 0)
                describes the final network, i.e. gcc[-1] is the size of the
                residual giant bicomponent, and T = len(n_ap) - 1.
    Only components that still contain APs are re-examined at later steps, so
    the cost of a step is proportional to the size of those components.  The
    per-node DFS state is packed into one row of a 2-d array (one cache line
    per node), which roughly halves the running time on large random graphs.
    """
    n = len(indptr) - 1
    DISC, LOW, PAR, CUR, END, COMP = 0, 1, 2, 3, 4, 5
    st = np.empty((n, 6), np.int64)      # DISC: -1 unvisited, -2 removed, else DFS number
    for v in range(n):
        st[v, DISC] = -1
        st[v, END] = indptr[v + 1]
    layer = np.full(n, -1, np.int32)
    stack = np.empty(n, np.int32)
    is_ap = np.zeros(n, np.bool_)
    comp_size = np.zeros(n, np.int64)
    comp_nap = np.zeros(n, np.int64)
    active = np.arange(n).astype(np.int32)
    nactive = n
    max_finished = 0          # largest component that no longer contains APs
    out_ap = []
    out_apg = []
    out_gcc = []
    t = 0
    while True:
        # ---- one Tarjan pass over the active nodes ----
        for i in range(nactive):
            st[active[i], DISC] = -1
        timer = 0
        ncomp = 0
        total_ap = 0
        for i in range(nactive):
            r = active[i]
            if st[r, DISC] != -1:
                continue
            sp = 0
            stack[0] = r
            st[r, DISC] = timer
            st[r, LOW] = timer
            st[r, CUR] = indptr[r]
            st[r, PAR] = -1
            st[r, COMP] = ncomp
            start_timer = timer
            timer += 1
            root_children = 0
            nap = 0
            while sp >= 0:
                v = stack[sp]
                cur = st[v, CUR]
                if cur < st[v, END]:
                    w = indices[cur]
                    st[v, CUR] = cur + 1
                    dw = st[w, DISC]
                    if dw == -2:
                        continue
                    if dw == -1:
                        st[w, PAR] = v
                        st[w, DISC] = timer
                        st[w, LOW] = timer
                        timer += 1
                        st[w, CUR] = indptr[w]
                        st[w, COMP] = ncomp
                        sp += 1
                        stack[sp] = w
                        if v == r:
                            root_children += 1
                    elif w != st[v, PAR] and dw < st[v, LOW]:
                        st[v, LOW] = dw
                else:
                    sp -= 1
                    if sp >= 0:
                        p = stack[sp]
                        lv = st[v, LOW]
                        if lv < st[p, LOW]:
                            st[p, LOW] = lv
                        if p != r and lv >= st[p, DISC] and not is_ap[p]:
                            is_ap[p] = True
                            nap += 1
            if root_children >= 2:
                is_ap[r] = True
                nap += 1
            comp_size[ncomp] = timer - start_timer
            comp_nap[ncomp] = nap
            total_ap += nap
            ncomp += 1
        # ---- statistics of step t ----
        big = max_finished
        big_ap = 0
        for c in range(ncomp):
            if comp_size[c] > big:
                big = comp_size[c]
                big_ap = comp_nap[c]
        out_ap.append(total_ap)
        out_apg.append(big_ap)
        out_gcc.append(big)
        if total_ap == 0 or (max_steps >= 0 and t >= max_steps):
            break
        # ---- remove all APs, keep only components that contained APs ----
        newn = 0
        for i in range(nactive):
            v = active[i]
            c = st[v, COMP]
            if comp_nap[c] == 0:
                if comp_size[c] > max_finished:
                    max_finished = comp_size[c]
                continue
            if is_ap[v]:
                is_ap[v] = False
                st[v, DISC] = -2
                layer[v] = t
            else:
                active[newn] = v
                newn += 1
        nactive = newn
        t += 1
    return (np.array(out_ap, dtype=np.int64), np.array(out_apg, dtype=np.int64),
            np.array(out_gcc, dtype=np.int64), layer)


# --------------------------------------------------------------------------- #
# articulation-point targeted attack (APTA)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def apta(indptr, indices, seed, max_removals=-1):
    """AP-targeted attack: repeatedly remove the most destructive articulation
    point of the giant component, i.e. the AP whose removal disconnects the
    largest number of nodes from it (ties broken uniformly at random).

    Returns (order, gcc): the removed nodes and gcc[i] = size of the giant
    component after i removals.  The attack stops when the giant component has
    no AP left (it is then the residual giant bicomponent of APTA).
    """
    np.random.seed(seed)
    n = len(indptr) - 1
    alive = np.ones(n, np.bool_)
    labels, sizes = connected_components(indptr, indices, alive)
    best = 0
    for c in range(len(sizes)):
        if sizes[c] > sizes[best]:
            best = c
    ingcc = np.zeros(n, np.bool_)
    nodes = np.empty(n, np.int32)
    ng = 0
    for v in range(n):
        if labels[v] == best:
            ingcc[v] = True
            nodes[ng] = v
            ng += 1
    disc = np.full(n, -1, np.int32)
    low = np.zeros(n, np.int32)
    parent = np.full(n, -1, np.int32)
    sub = np.zeros(n, np.int64)
    sepsum = np.zeros(n, np.int64)   # total size of child subtrees cut off by v
    sepmax = np.zeros(n, np.int64)   # largest such subtree
    it = np.zeros(n, np.int64)
    stack = np.empty(n, np.int32)
    pre = np.empty(n, np.int32)      # nodes in DFS preorder
    newnodes = np.empty(n, np.int32)
    order = []
    gcc = [ng]
    while ng > 2 and (max_removals < 0 or len(order) < max_removals):
        for i in range(ng):
            v = nodes[i]
            disc[v] = -1
            sepsum[v] = 0
            sepmax[v] = 0
        r = nodes[0]
        sp = 0
        stack[0] = r
        disc[r] = 0
        low[r] = 0
        pre[0] = r
        timer = 1
        it[r] = indptr[r]
        parent[r] = -1
        sub[r] = 1
        while sp >= 0:
            v = stack[sp]
            if it[v] < indptr[v + 1]:
                w = indices[it[v]]
                it[v] += 1
                if not ingcc[w]:
                    continue
                if disc[w] == -1:
                    parent[w] = v
                    disc[w] = timer
                    low[w] = timer
                    pre[timer] = w
                    timer += 1
                    it[w] = indptr[w]
                    sub[w] = 1
                    sp += 1
                    stack[sp] = w
                elif w != parent[v] and disc[w] < low[v]:
                    low[v] = disc[w]
            else:
                sp -= 1
                if sp >= 0:
                    p = stack[sp]
                    sub[p] += sub[v]
                    if low[v] < low[p]:
                        low[p] = low[v]
                    if p == r or low[v] >= disc[p]:
                        sepsum[p] += sub[v]
                        if sub[v] > sepmax[p]:
                            sepmax[p] = sub[v]
        # destructivity of every AP = nodes cut off from the largest remaining piece
        bestd = 0
        bestv = -1
        nties = 0
        for i in range(ng):
            v = nodes[i]
            if sepsum[v] == 0:
                continue
            rest = ng - 1 - sepsum[v]
            if v == r and sepsum[v] == sepmax[v]:
                continue                      # root with a single child: not an AP
            largest = rest if rest > sepmax[v] else sepmax[v]
            d = ng - 1 - largest
            if d > bestd:
                bestd = d
                bestv = v
                nties = 1
            elif d == bestd and d > 0:
                nties += 1
                if np.random.random() < 1.0 / nties:
                    bestv = v
        if bestv == -1:
            break
        v = bestv
        rest = ng - 1 - sepsum[v]
        # collect the nodes of the largest remaining piece
        keep_child = -1
        if sepmax[v] > rest:
            for e in range(indptr[v], indptr[v + 1]):
                w = indices[e]
                if ingcc[w] and parent[w] == v and (v == r or low[w] >= disc[v]) and sub[w] == sepmax[v]:
                    keep_child = w
                    break
        newn = 0
        if keep_child != -1:
            lo = disc[keep_child]
            hi = lo + sub[keep_child]
            for i in range(ng):
                ingcc[nodes[i]] = False
            for j in range(lo, hi):
                w = pre[j]
                ingcc[w] = True
                newnodes[newn] = w
                newn += 1
        else:
            ingcc[v] = False
            for e in range(indptr[v], indptr[v + 1]):
                w = indices[e]
                if ingcc[w] and parent[w] == v and (v == r or low[w] >= disc[v]):
                    for j in range(disc[w], disc[w] + sub[w]):
                        ingcc[pre[j]] = False
            for i in range(ng):
                w = nodes[i]
                if ingcc[w]:
                    newnodes[newn] = w
                    newn += 1
        alive[v] = False
        for i in range(newn):
            nodes[i] = newnodes[i]
        ng = newn
        order.append(v)
        gcc.append(ng)
    return np.array(order, dtype=np.int32), np.array(gcc, dtype=np.int64), ingcc
