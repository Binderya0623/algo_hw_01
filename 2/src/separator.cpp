#include "separator.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace lt {

namespace {

double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Lemma 2 on the shrunken, triangulated graph H with spanning tree `par`
// (Steps 8 and 9 of the partitioning algorithm).
// ---------------------------------------------------------------------------
struct CycleFinder {
    const PlanarGraph& H;
    const std::vector<int>& par;     // par[v]: half-edge from v to its tree parent, -1 for the root
    const std::vector<Cost>& cost;   // vertex costs in H
    Cost W;                          // total cost of the original graph (the "1" of the paper)
    std::vector<Cost> desc;          // cost of all descendants of v, including v
    std::vector<int> tin, tout, pre; // preorder numbering of the tree: subtree(v) = pre[tin[v] .. tout[v])
    std::vector<char> on;            // on[v]: v lies on the current cycle
    Cost totalH = 0;
    long long scanned = 0, path_steps = 0, iterations = 0, n_case2 = 0, n_case3b = 0, n_case3c = 0;
    long long ops = 0;      // elementary steps outside the scans (set-up, marking, unmarking)

    CycleFinder(const PlanarGraph& h, const std::vector<int>& p, const std::vector<Cost>& c, Cost w)
        : H(h), par(p), cost(c), W(w) {
        const int n = H.n;
        // vertices are numbered in breadth-first order, so parents precede children
        desc = cost;
        std::vector<int> size(n, 1);
        for (int v = n - 1; v > 0; --v) {
            int p_ = H.dst(par[v]);
            desc[p_] += desc[v];
            size[p_] += size[v];
        }
        totalH = desc[0];
        tin.assign(n, 0);
        tout.assign(n, 0);
        pre.assign(n, 0);
        std::vector<int> slot(n, 0);
        tin[0] = 0;
        slot[0] = 1;
        for (int v = 1; v < n; ++v) {
            int p_ = H.dst(par[v]);
            tin[v] = slot[p_];
            slot[p_] += size[v];
            slot[v] = tin[v] + 1;
        }
        for (int v = 0; v < n; ++v) {
            tout[v] = tin[v] + size[v];
            pre[tin[v]] = v;
        }
        on.assign(n, 0);
        ops += 4LL * n;
    }

    int parent(int v) const { return H.dst(par[v]); }
    bool is_anc(int a, int b) const { return tin[a] <= tin[b] && tin[b] < tout[a]; }   // a ancestor of (or equal to) b
    bool is_tree(int h) const { return par[H.org[h]] == h || par[H.dst(h)] == (h ^ 1); }

    // Enumerates, one unit of work per call of step(), the half-edges that leave
    // the fundamental cycle of the non-tree half-edge g = (p -> q) towards its
    // left side.  M is the lowest common ancestor of p and q.  The cycle is
    // traversed as  p -> q, q up to M, M down to p;  at a cycle vertex u the
    // edges on the left lie clockwise after the half-edge to the predecessor of
    // u and before the half-edge to its successor.  `acc` accumulates the cost
    // associated with the scanned tree edges (Step 8): the descendant cost of w
    // for a tree edge (u, w) to a child w, and the total cost minus the
    // descendant cost of u for the tree edge from u to its parent.
    struct Scan {
        const CycleFinder& c;
        int g, M;
        int phase = 0;        // 0: path q..M, 1: path p..M, 2: at M, 3: finished
        int u = 0, from = 0, h = 0, end = 0, fromQ = 0, fromP = 0;
        Cost acc = 0;
        long long work = 0;
        std::vector<int>* children = nullptr;   // if set: collects the scanned tree children
        bool above = false;                     // the tree edge from M to its parent is on the left

        Scan(const CycleFinder& c_, int g_, int M_, std::vector<int>* rec = nullptr) : c(c_), g(g_), M(M_), children(rec) {
            u = c.H.dst(g);
            from = g ^ 1;
            enter();
        }
        void enter() {
            const PlanarGraph& H = c.H;
            if (phase == 0) {
                if (u != M) {
                    h = H.cw[from];
                    end = c.par[u];
                    return;
                }
                fromQ = from;
                phase = 1;
                u = H.org[g];
                from = g;
            }
            if (u != M) {
                h = H.cw[c.par[u]];
                end = from;
                return;
            }
            fromP = from;
            phase = 2;
            h = H.cw[fromQ];
            end = fromP;
        }
        bool step() {
            ++work;
            if (phase == 3) return false;
            const PlanarGraph& H = c.H;
            if (h != end) {
                int t = H.dst(h);
                if (c.par[t] == (h ^ 1)) {
                    acc += c.desc[t];
                    if (children) children->push_back(t);
                } else if (c.par[u] == h) {
                    acc += c.totalH - c.desc[u];
                    above = true;
                }
                h = H.cw[h];
                return true;
            }
            if (phase == 2) {
                phase = 3;
                return false;
            }
            from = c.par[u] ^ 1;
            u = c.parent(u);
            enter();
            return true;
        }
        void run() {
            while (step()) {
            }
        }
    };

    // Returns side[v] for every vertex of H: 0 = inside the final cycle, 1 = outside, 2 = on the cycle.
    std::vector<char> run(bool check) {
        const int n = H.n;
        // ---- Step 8: any non-tree edge, its cycle, and the cost on both sides ----
        int e = -1;
        for (int h = 0; h < H.num_half_edges(); h += 2)
            if (!is_tree(h)) {
                e = h;
                break;
            }
        if (e < 0) throw std::logic_error("lipton-tarjan: shrunken graph has no non-tree edge");
        int a = H.org[e], b = H.dst(e);
        int L = a;
        while (!is_anc(L, b)) L = parent(L);
        for (int u = a; u != L; u = parent(u), ++ops) on[u] = 1;
        for (int u = b; u != L; u = parent(u), ++ops) on[u] = 1;
        on[L] = 1;
        ops += e / 2 + 1;                 // search for the first non-tree edge
        Scan left(*this, e, L), right(*this, e ^ 1, L);
        left.run();
        right.run();
        scanned += left.work + right.work;
        Cost inside = left.acc;
        if (right.acc > left.acc) {      // call the more costly side the "inside": keep it on the left of e
            e ^= 1;
            std::swap(a, b);
            inside = right.acc;
        }
        // ---- Step 9: shrink the cycle until its inside costs at most 2/3 ----
        while (3 * inside > 2 * W) {
            if (++iterations > 8LL * n + 16) throw std::logic_error("lipton-tarjan: Step 9 does not terminate");
            const int f1 = H.face_next(e);        // b -> y
            const int y = H.dst(f1);
            const int f2 = H.face_next(f1);       // y -> a
            assert(H.dst(f2) == a && y != a && y != b);
            const bool t1 = is_tree(f1), t2 = is_tree(f2);
            if (t1 && t2) throw std::logic_error("lipton-tarjan: empty cycle with positive inside cost");
            if (t1 || t2) {
                // one of (a, y), (y, b) is a tree edge; the other one is the new non-tree edge
                const int stay = t1 ? a : b;      // endpoint of e that is kept
                if (on[y]) {
                    on[t1 ? b : a] = 0;           // (case 2) same inside, one face and one cycle vertex less
                    ++n_case2;
                } else {
                    on[y] = 1;                    // (case 3b) y moves from the inside onto the cycle
                    inside -= cost[y];
                    ++n_case3b;
                }
                if (is_anc(y, stay)) L = y;
                e = t1 ? (f2 ^ 1) : (f1 ^ 1);
            } else {
                // (case 3c) neither is a tree edge: follow the tree path from y to the cycle
                ++n_case3c;
                int z = y;
                Cost path_cost = 0;
                while (!on[z]) {
                    path_cost += cost[z];
                    z = parent(z);
                    ++path_steps;
                }
                const bool z_on_a = is_anc(z, a);            // z on the tree path from a to L (else: from b)
                const int L1 = z_on_a ? z : L;               // lca of the (a, y) cycle
                const int L2 = z_on_a ? L : z;               // lca of the (y, b) cycle
                for (int u = y; u != z; u = parent(u), ++ops) on[u] = 1;
                Scan s1(*this, f2 ^ 1, L1), s2(*this, f1 ^ 1, L2);
                // scan the two cycles alternately, stop when one of them is exhausted
                int finished = 0;
                for (;;) {
                    if (!s1.step()) {
                        finished = 1;
                        break;
                    }
                    if (!s2.step()) {
                        finished = 2;
                        break;
                    }
                }
                scanned += s1.work + s2.work;
                Cost in1, in2;
                if (finished == 1) {
                    in1 = s1.acc;
                    in2 = inside - path_cost - in1;
                } else {
                    in2 = s2.acc;
                    in1 = inside - path_cost - in2;
                }
                if (in1 >= in2) {                 // keep the (a, y) cycle
                    if (z_on_a) {
                        for (int u = b; u != L; u = parent(u), ++ops) on[u] = 0;
                        if (z != L)
                            for (int u = parent(z);; u = parent(u)) {
                                on[u] = 0;
                                ++ops;
                                if (u == L) break;
                            }
                    } else {
                        for (int u = b; u != z; u = parent(u), ++ops) on[u] = 0;
                    }
                    e = f2 ^ 1;
                    inside = in1;
                    L = L1;
                } else {                          // keep the (y, b) cycle
                    if (z_on_a) {
                        for (int u = a; u != z; u = parent(u), ++ops) on[u] = 0;
                    } else {
                        for (int u = a; u != L; u = parent(u), ++ops) on[u] = 0;
                        for (int u = parent(z);; u = parent(u)) {
                            on[u] = 0;
                            ++ops;
                            if (u == L) break;
                        }
                    }
                    e = f1 ^ 1;
                    inside = in2;
                    L = L2;
                }
            }
            a = H.org[e];
            b = H.dst(e);
        }
        // ---- classify the vertices with respect to the final cycle ----
        std::vector<char> side(n, 1);
        std::vector<int> kids;
        Scan fin(*this, e, L, &kids);
        fin.run();
        scanned += fin.work;
        ops += 2LL * n;                   // the two passes over all vertices below
        for (int t : kids)
            for (int i = tin[t]; i < tout[t]; ++i) side[pre[i]] = 0;
        if (fin.above) {
            for (int i = 0; i < tin[L]; ++i) side[pre[i]] = 0;
            for (int i = tout[L]; i < n; ++i) side[pre[i]] = 0;
        }
        if (check) {
            // the marks must describe exactly the fundamental cycle of e
            std::vector<char> cyc(n, 0);
            int l = a;
            while (!is_anc(l, b)) l = parent(l);
            if (l != L) throw std::logic_error("check: wrong lowest common ancestor");
            for (int u = a; u != L; u = parent(u)) cyc[u] = 1;
            for (int u = b; u != L; u = parent(u)) cyc[u] = 1;
            cyc[L] = 1;
            if (cyc != on) throw std::logic_error("check: cycle marks out of date");
            Cost in = 0, out = 0;
            for (int v = 0; v < n; ++v) {
                if (on[v]) continue;
                (side[v] == 0 ? in : out) += cost[v];
            }
            if (in != inside || in != fin.acc) throw std::logic_error("check: incremental inside cost is wrong");
            if (3 * in > 2 * W || 3 * out > 2 * W) throw std::logic_error("check: cycle is not balanced");
            for (int h = 0; h < H.num_half_edges(); ++h) {
                int u = H.org[h], v = H.dst(h);
                if (!on[u] && !on[v] && side[u] != side[v]) throw std::logic_error("check: edge crosses the cycle");
            }
        }
        for (int v = 0; v < n; ++v)
            if (on[v]) side[v] = 2;
        return side;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Step 7 (second half): triangulation
// ---------------------------------------------------------------------------
void triangulate(PlanarGraph& H, long long* operations) {
    const int H0 = H.num_half_edges();
    long long ops = H0;
    std::vector<char> seen(H0, 0);
    std::vector<int> out, nxt, prv;
    for (int s = 0; s < H0; ++s) {
        if (seen[s]) continue;
        out.clear();
        int h = s;
        do {
            seen[h] = 1;
            out.push_back(h);       // out[i] leaves the i-th corner of the face
            h = H.face_next(h);
        } while (h != s);
        const int d = static_cast<int>(out.size());
        ops += d;
        if (d <= 3) continue;
        nxt.resize(d);
        prv.resize(d);
        for (int i = 0; i < d; ++i) {
            nxt[i] = (i + 1) % d;
            prv[i] = (i + d - 1) % d;
        }
        // cut off corners: corner i with neighbours p, q on the face is replaced by
        // the new edge (v_p, v_q) whenever v_p != v_q (so no loop is ever created)
        int i = 1, remaining = d, fails = 0;
        ops += d;
        while (remaining > 3 && fails <= remaining) {
            ++ops;
            const int p = prv[i], q = nxt[i];
            const int vp = H.org[out[p]], vq = H.org[out[q]];
            if (vp != vq) {
                // the new edge lies inside the face: at v_p between the face's incoming
                // and outgoing half-edges, and the same at v_q
                const int g = H.add_edge(vp, out[prv[p]] ^ 1, vq, out[i] ^ 1);
                out[p] = g;
                nxt[p] = q;
                prv[q] = p;
                --remaining;
                fails = 0;
                i = q;
            } else {
                ++fails;
                i = nxt[i];
            }
        }
    }
    if (operations) *operations += ops;
}

int add_vertex_in_face(PlanarGraph& g, int h) {
    std::vector<int> out;
    int x = h;
    do {
        out.push_back(x);
        x = g.face_next(x);
    } while (x != h);
    const int d = static_cast<int>(out.size());
    const int z = g.add_vertex();
    std::vector<int> seen_v;
    int first_z = -1;
    for (int i = 0; i < d; ++i) {
        const int v = g.org[out[i]];
        if (std::find(seen_v.begin(), seen_v.end(), v) != seen_v.end()) continue;
        seen_v.push_back(v);
        // at v the new edge lies in the corner between the incoming and outgoing half-edges
        // of the face; around z the boundary vertices appear in reverse face order
        const int e = g.add_edge(v, out[(i + d - 1) % d] ^ 1, z, first_z);
        if (first_z < 0) first_z = e ^ 1;
    }
    return z;
}

// ---------------------------------------------------------------------------
// Step 6: shrinking a subtree of an embedded planar graph (Fig. 6 of the paper)
// ---------------------------------------------------------------------------
PlanarGraph shrink_tree(const PlanarGraph& G, int root, const std::vector<char>& in_tree, const std::vector<int>& par,
                        const std::vector<int>& hid, const std::vector<int>& verts, std::vector<int>& x_edge,
                        std::vector<int>& map, long long* operations) {
    const int nH = static_cast<int>(verts.size());
    long long ops = G.n + G.num_half_edges();     // degree count of the tree, initialisation of map
    // Scan the edges incident to the tree clockwise around the tree.  The first edge
    // (v, w) found for a kept vertex w becomes the edge (x, w); later ones would be
    // multiple edges and edges inside the tree would be loops: both are deleted.
    std::vector<int> keep(nH, -1);          // keep[hid[w]] = half-edge w -> v of the scanned edge (v, w)
    std::vector<int> x_order;               // kept vertices in the order of the scan = rotation of x
    {
        long long total = 0;
        for (int v = 0; v < G.n; ++v)
            if (in_tree[v]) total += G.degree(v);
        int h = G.first[root];
        ops += 2 * total;
        for (long long cnt = 0; cnt < total; ++cnt) {
            const int u = G.org[h], w = G.dst(h);
            if (in_tree[w] && par[w] == (h ^ 1)) {
                h = G.cw[h ^ 1];            // tree edge to a child: continue around the child
            } else if (par[u] == h) {
                h = G.cw[h ^ 1];            // back at the edge to the parent: continue around the parent
            } else {
                if (hid[w] >= 1 && keep[hid[w]] < 0) {
                    keep[hid[w]] = h ^ 1;
                    x_order.push_back(w);
                }
                h = G.cw[h];
            }
        }
    }
    PlanarGraph H(nH);
    map.assign(G.num_half_edges(), -1);     // half-edge of G -> half-edge of H (edges between kept vertices)
    int mH = 0;
    for (int hv = 1; hv < nH; ++hv) {
        const int u = verts[hv];
        int h = G.first[u];
        if (h < 0) continue;
        do {
            if (map[h] < 0 && hid[G.dst(h)] >= 1) {
                map[h] = 2 * mH;
                map[h ^ 1] = 2 * mH + 1;
                ++mH;
            }
            ops += 2;                           // this pass and the rotation pass below
            h = G.cw[h];
        } while (h != G.first[u]);
    }
    const int first_x_edge = mH;
    mH += static_cast<int>(x_order.size());
    H.reserve_edges(3 * static_cast<std::size_t>(nH));       // room for the triangulation
    H.org.assign(2 * static_cast<std::size_t>(mH), 0);
    H.cw.assign(2 * static_cast<std::size_t>(mH), 0);
    H.ccw.assign(2 * static_cast<std::size_t>(mH), 0);
    x_edge.assign(nH, -1);                  // x_edge[hv] = half-edge hv -> x
    for (std::size_t j = 0; j < x_order.size(); ++j) {
        const int hx = 2 * (first_x_edge + static_cast<int>(j));
        const int nx = 2 * (first_x_edge + static_cast<int>((j + 1) % x_order.size()));
        H.org[hx] = 0;
        H.org[hx + 1] = hid[x_order[j]];
        H.cw[hx] = nx;
        H.ccw[nx] = hx;
        x_edge[hid[x_order[j]]] = hx + 1;
    }
    if (!x_order.empty()) H.first[0] = 2 * first_x_edge;
    for (int hv = 1; hv < nH; ++hv) {
        const int u = verts[hv];
        int prev = -1, firsth = -1, h = G.first[u];
        if (h < 0) continue;
        do {
            int nh = -1;
            if (map[h] >= 0) {
                nh = map[h];
                H.org[nh] = hv;
            } else if (h == keep[hv]) {
                nh = x_edge[hv];
            }
            if (nh >= 0) {
                if (prev < 0) {
                    firsth = nh;
                } else {
                    H.cw[prev] = nh;
                    H.ccw[nh] = prev;
                }
                prev = nh;
            }
            h = G.cw[h];
        } while (h != G.first[u]);
        if (firsth >= 0) {
            H.cw[prev] = firsth;
            H.ccw[firsth] = prev;
            H.first[hv] = firsth;
        }
    }
    if (operations) *operations += ops + 3LL * nH + static_cast<long long>(x_order.size());
    return H;
}

// ---------------------------------------------------------------------------
// The partitioning algorithm (Section 3 of the paper)
// ---------------------------------------------------------------------------
std::vector<char> separate(const PlanarGraph& G, const std::vector<Cost>& cost_in, const Options& opt, Stats* stats) {
    const double t_begin = now();
    const int n = G.n;
    Stats st;
    st.n = n;
    st.m = G.num_edges();
    std::vector<Cost> unit;
    if (cost_in.empty()) unit.assign(n, 1);
    const std::vector<Cost>& cost = cost_in.empty() ? unit : cost_in;
    if (static_cast<int>(cost.size()) != n) throw std::invalid_argument("separate: cost vector has wrong length");
    Cost W = 0;
    for (Cost c : cost) {
        if (c < 0) throw std::invalid_argument("separate: negative vertex cost");
        W += c;
    }
    std::vector<char> part(n, PART_B);
    long long ops = 2LL * n;                  // cost sum and the final statistics
    auto finish = [&]() {
        st.operations = ops;
        for (int v = 0; v < n; ++v) {
            ++st.size[static_cast<int>(part[v])];
            st.cost[static_cast<int>(part[v])] += cost[v];
        }
        st.total_cost = W;
        st.t_total = now() - t_begin;
        if (stats) *stats = st;
    };
    if (n == 0) {
        finish();
        return part;
    }

    // ---- Step 1 is the input: G is given with a planar embedding ----

    // ---- Step 2: connected components and their costs ----
    double t0 = now();
    std::vector<int> comp(n, -1), queue(n);
    std::vector<Cost> comp_cost;
    std::vector<int> comp_size, comp_first;
    for (int s = 0; s < n; ++s) {
        if (comp[s] >= 0) continue;
        const int c = static_cast<int>(comp_cost.size());
        int head = 0, tail = 0;
        queue[tail++] = s;
        comp[s] = c;
        Cost cc = 0;
        while (head < tail) {
            const int v = queue[head++];
            cc += cost[v];
            ++ops;
            int h = G.first[v];
            if (h < 0) continue;
            do {
                const int w = G.dst(h);
                if (comp[w] < 0) {
                    comp[w] = c;
                    queue[tail++] = w;
                }
                ++ops;
                h = G.cw[h];
            } while (h != G.first[v]);
        }
        comp_cost.push_back(cc);
        comp_size.push_back(tail);
        comp_first.push_back(s);
    }
    st.components = static_cast<int>(comp_cost.size());
    const int heavy = static_cast<int>(std::max_element(comp_cost.begin(), comp_cost.end()) - comp_cost.begin());
    st.component_size = comp_size[heavy];
    st.t_components = now() - t0;
    if (3 * comp_cost[heavy] <= 2 * W) {
        // No component costs more than 2/3: the separator is empty (proof of Theorem 4).
        st.case_used = 0;
        if (3 * comp_cost[heavy] > W) {
            for (int v = 0; v < n; ++v) part[v] = comp[v] == heavy ? PART_A : PART_B;
        } else {
            // A = V_1 u ... u V_i with i minimal such that the cost exceeds 1/3
            std::vector<char> in_a(comp_cost.size(), 0);
            Cost acc = 0;
            for (std::size_t c = 0; c < comp_cost.size(); ++c) {
                in_a[c] = 1;
                acc += comp_cost[c];
                if (3 * acc > W) break;
            }
            for (int v = 0; v < n; ++v) part[v] = in_a[comp[v]] ? PART_A : PART_B;
        }
        finish();
        return part;
    }

    // ---- Step 3: breadth-first spanning tree of the most costly component ----
    t0 = now();
    int root = comp_first[heavy];
    if (opt.root >= 0 && opt.root < n && comp[opt.root] == heavy) root = opt.root;
    const int nc = comp_size[heavy];
    std::vector<int> level(n, -1), par(n, -1);    // par[v]: half-edge from v to its BFS parent
    std::vector<int>& order = queue;              // vertices of the component in BFS order
    std::vector<int> level_start;                 // order[level_start[l] .. level_start[l+1]) is level l
    {
        int head = 0, tail = 0;
        order[tail++] = root;
        level[root] = 0;
        level_start.push_back(0);
        while (head < tail) {
            const int v = order[head];
            if (level[v] == static_cast<int>(level_start.size())) level_start.push_back(head);
            ++head;
            ++ops;
            int h = G.first[v];
            if (h < 0) continue;
            do {
                const int w = G.dst(h);
                if (level[w] < 0) {
                    level[w] = level[v] + 1;
                    par[w] = h ^ 1;
                    order[tail++] = w;
                }
                ++ops;
                h = G.cw[h];
            } while (h != G.first[v]);
        }
        level_start.push_back(tail);              // start of the empty level r + 1
    }
    const int nlev = static_cast<int>(level_start.size()) - 1;      // levels 0 .. r, r = nlev - 1
    ops += 3LL * n;                               // the arrays level, par and comp
    ops += 3LL * nc + 2LL * nlev;                 // Steps 4, 5 and Lemma 3: costs of the levels, l0, l1, l2
    st.levels = nlev;
    auto L = [&](int l) -> long long { return l < nlev ? level_start[l + 1] - level_start[l] : 0; };
    st.t_bfs = now() - t0;

    // ---- Step 4: level l1 where the cumulative cost reaches 1/2 ----
    t0 = now();
    std::vector<Cost> cum(nlev + 1, 0);           // cum[l] = cost of levels 0 .. l-1
    for (int l = 0; l < nlev; ++l) {
        Cost c = 0;
        for (int i = level_start[l]; i < level_start[l + 1]; ++i) c += cost[order[i]];
        cum[l + 1] = cum[l] + c;
    }
    int l1 = 0;
    while (2 * cum[l1 + 1] < W) ++l1;             // cost(0..l1-1) < 1/2 <= cost(0..l1)
    const long long k = level_start[l1 + 1];      // vertices on levels 0 .. l1

    // ---- Step 5: levels l0 <= l1 < l2 with few vertices ----
    // highest l0 <= l1 with L(l0) + 2 (l1 - l0) <= 2 sqrt(k); lowest l2 >= l1 + 1 with
    // L(l2) + 2 (l2 - l1 - 1) <= 2 sqrt(n - k)    (integer arithmetic: compare squares)
    int l0 = l1;
    while (true) {
        const long long q = L(l0) + 2LL * (l1 - l0);
        if (q * q <= 4 * k) break;
        if (--l0 < 0) throw std::logic_error("lipton-tarjan: no level l0 (impossible)");
    }
    int l2 = l1 + 1;
    while (true) {
        const long long q = L(l2) + 2LL * (l2 - l1 - 1);
        if (q * q <= 4 * (static_cast<long long>(nc) - k)) break;
        if (++l2 > nlev) throw std::logic_error("lipton-tarjan: no level l2 (impossible)");
    }
    st.l0 = l0;
    st.l1 = l1;
    st.l2 = l2;
    st.k = k;
    st.level_size_l0 = static_cast<int>(L(l0));
    st.level_size_l2 = static_cast<int>(L(l2));

    // ---- Lemma 3: delete levels l0 and l2 ----
    const Cost cost_top = cum[l0];                                   // levels 0 .. l0-1
    const Cost cost_mid = cum[std::min(l2, nlev)] - cum[l0 + 1];     // levels l0+1 .. l2-1
    const Cost cost_bot = cum[nlev] - cum[std::min(l2 + 1, nlev)];   // levels l2+1 ..
    // side_of[v] in {0, 1} for the vertices of the component outside the separator
    std::vector<char> in_first(n, 0);     // 1: vertex belongs to the first of the two parts
    std::vector<char> in_sep(n, 0);
    for (int i = level_start[l0]; i < level_start[l0 + 1]; ++i) in_sep[order[i]] = 1;
    if (l2 < nlev)
        for (int i = level_start[l2]; i < level_start[l2 + 1]; ++i) in_sep[order[i]] = 1;
    st.t_levels = now() - t0;

    if (3 * cost_mid <= 2 * W) {
        // the middle part is light: A = most costly of the three parts, B = the other two
        st.case_used = 1;
        int which = 0;      // 0 top, 1 middle, 2 bottom
        Cost best = cost_top;
        if (cost_mid > best) {
            best = cost_mid;
            which = 1;
        }
        if (cost_bot > best) which = 2;
        for (int i = 0; i < nc; ++i) {
            const int v = order[i], l = level[v];
            const int p = l < l0 ? 0 : (l > l2 ? 2 : 1);
            in_first[v] = (p == which);
        }
    } else {
        // the middle part is too costly: split it with a cycle (Lemma 2)
        const int mid_begin = level_start[l0 + 1], mid_end = level_start[l2];
        int heavy_vertex = -1;
        for (int i = mid_begin; i < mid_end; ++i)
            if (3 * cost[order[i]] > W) heavy_vertex = order[i];
        if (heavy_vertex >= 0) {
            // "Assume no vertex has cost exceeding 1/3; otherwise the lemma is true."
            st.case_used = 3;
            in_sep[heavy_vertex] = 1;
            st.cycle_vertices = 1;
            for (int i = mid_begin; i < mid_end; ++i) in_first[order[i]] = 1;
        } else {
            st.case_used = 2;
            // ---- Step 6: shrink levels 0..l0 to one vertex x, delete levels >= l2 ----
            t0 = now();
            const int nH = 1 + (mid_end - mid_begin);
            std::vector<int> hid(n, -1);                     // index in H (x = 0, then BFS order)
            std::vector<int> verts(nH, -1);
            for (int i = mid_begin; i < mid_end; ++i) {
                hid[order[i]] = 1 + i - mid_begin;
                verts[1 + i - mid_begin] = order[i];
            }
            std::vector<char> in_tree(n, 0);
            for (int i = 0; i < mid_begin; ++i) in_tree[order[i]] = 1;
            std::vector<int> x_edge, map;
            ops += 2LL * n + nH;
            PlanarGraph H = shrink_tree(G, root, in_tree, par, hid, verts, x_edge, map, &ops);
            const int mH = H.num_edges();
            // ---- Step 7 (first half): breadth-first spanning tree rooted at x ----
            std::vector<int> parH(nH, -1);
            for (int hv = 1; hv < nH; ++hv)
                parH[hv] = level[verts[hv]] == l0 + 1 ? x_edge[hv] : map[par[verts[hv]]];
            st.shrunk_vertices = nH;
            st.shrunk_edges = mH;
            st.t_shrink = now() - t0;

            // ---- Step 7 (second half): descendant costs (in CycleFinder) and triangulation ----
            t0 = now();
            triangulate(H, &ops);
            st.added_edges = H.num_edges() - mH;
            st.t_triangulate = now() - t0;
            if (opt.check) {
                if (!check_structure(H).empty()) throw std::logic_error("check: shrunken graph: " + check_structure(H));
                if (!is_planar_embedding(H)) throw std::logic_error("check: shrunken graph is not planar");
                if (H.num_edges() != 3 * nH - 6) throw std::logic_error("check: triangulation has wrong size");
                for (int h = 0; h < H.num_half_edges(); ++h)
                    if (H.face_next(H.face_next(H.face_next(h))) != h) throw std::logic_error("check: non-triangular face");
            }

            // ---- Steps 8 and 9 ----
            t0 = now();
            std::vector<Cost> costH(nH, 0);                          // x has cost zero
            for (int i = mid_begin; i < mid_end; ++i) costH[1 + i - mid_begin] = cost[order[i]];
            CycleFinder finder(H, parH, costH, W);
            const std::vector<char> side = finder.run(opt.check);
            st.step9_iterations = finder.iterations;
            st.step9_case2 = finder.n_case2;
            st.step9_case3b = finder.n_case3b;
            st.step9_case3c = finder.n_case3c;
            st.step9_scanned = finder.scanned;
            st.step9_path = finder.path_steps;
            ops += finder.ops + finder.scanned + finder.path_steps + finder.iterations + 3LL * nH;
            // Lemma 3: A* = the more costly side of the cycle; the other side joins the
            // vertices above level l0 and below level l2
            Cost side_cost[3] = {0, 0, 0};
            for (int i = mid_begin; i < mid_end; ++i) side_cost[static_cast<int>(side[1 + i - mid_begin])] += cost[order[i]];
            const char big_side = side_cost[0] >= side_cost[1] ? 0 : 1;
            for (int i = mid_begin; i < mid_end; ++i) {
                const int v = order[i];
                const char s = side[1 + i - mid_begin];
                if (s == 2) {
                    in_sep[v] = 1;
                    ++st.cycle_vertices;
                } else {
                    in_first[v] = (s == big_side);
                }
            }
            st.t_cycle = now() - t0;
        }
    }

    // ---- Step 10: assemble the partition (proofs of Lemma 3 and Theorem 4) ----
    t0 = now();
    ops += 2LL * nc;
    Cost c_first = 0, c_second = 0;
    for (int i = 0; i < nc; ++i) {
        const int v = order[i];
        if (in_sep[v]) continue;
        (in_first[v] ? c_first : c_second) += cost[v];
    }
    // Theorem 4: A = the more costly of the two parts of the component found by
    // Lemma 3; everything else outside the separator (including all other
    // components) goes to B
    const char first_label = c_first >= c_second ? PART_A : PART_B;
    for (int i = 0; i < nc; ++i) {
        const int v = order[i];
        if (in_sep[v])
            part[v] = PART_C;
        else if (in_first[v])
            part[v] = first_label;
        else
            part[v] = first_label == PART_A ? PART_B : PART_A;
    }
    st.t_finish = now() - t0;
    finish();
    return part;
}

// ---------------------------------------------------------------------------
// Corollary 3
// ---------------------------------------------------------------------------
std::vector<char> separate_half(const PlanarGraph& G, const std::vector<Cost>& cost_in, HalfStats* stats) {
    const double t_begin = now();
    const int n = G.n;
    std::vector<Cost> unit;
    if (cost_in.empty()) unit.assign(n, 1);
    const std::vector<Cost>& cost = cost_in.empty() ? unit : cost_in;
    HalfStats hs;
    std::vector<char> part(n, PART_C);
    // A_i, B_i, C_i, D_i of the proof; D is kept as an embedded graph with a map to G
    std::vector<int> A, B;
    Cost costA = 0, costB = 0;
    PlanarGraph D = G;
    std::vector<int> orig(n);
    for (int v = 0; v < n; ++v) orig[v] = v;
    while (D.n > 0) {
        ++hs.rounds;
        const std::vector<char> p = separate(D, {});            // Corollary 2 on the subgraph induced by D
        Cost ca = 0, cb = 0;
        for (int v = 0; v < D.n; ++v) {
            if (p[v] == PART_A) ca += cost[orig[v]];
            if (p[v] == PART_B) cb += cost[orig[v]];
        }
        const char small = ca <= cb ? PART_A : PART_B;          // A*: the part with no more cost
        const char large = small == PART_A ? PART_B : PART_A;   // B*: becomes D_i
        for (int v = 0; v < D.n; ++v)
            if (p[v] == small) A.push_back(orig[v]);
        costA += std::min(ca, cb);
        if (costA > costB) {                                    // A_i = the set with less cost
            std::swap(A, B);
            std::swap(costA, costB);
        }
        std::vector<char> keep(D.n);
        for (int v = 0; v < D.n; ++v) keep[v] = (p[v] == large);
        std::vector<int> new_id;
        PlanarGraph next = induced_subgraph(D, keep, new_id);
        std::vector<int> next_orig(next.n);
        for (int v = 0; v < D.n; ++v)
            if (new_id[v] >= 0) next_orig[new_id[v]] = orig[v];
        D = std::move(next);
        orig = std::move(next_orig);
    }
    for (int v : A) part[v] = PART_A;
    for (int v : B) part[v] = PART_B;
    for (int v = 0; v < n; ++v) {
        ++hs.size[static_cast<int>(part[v])];
        hs.cost[static_cast<int>(part[v])] += cost[v];
    }
    hs.t_total = now() - t_begin;
    if (stats) *stats = hs;
    return part;
}

// ---------------------------------------------------------------------------
// Theorem 5: finite element graphs
// ---------------------------------------------------------------------------
namespace {
// boundary vertex lists of all element faces (faces other than the outer one)
std::vector<std::vector<int>> element_faces(const PlanarGraph& S, int outer, std::vector<int>* rep = nullptr) {
    std::vector<std::vector<int>> faces;
    std::vector<char> seen(S.num_half_edges(), 0);
    if (outer >= 0) {
        int x = outer;
        do {
            seen[x] = 1;
            x = S.face_next(x);
        } while (x != outer);
    }
    for (int h = 0; h < S.num_half_edges(); ++h) {
        if (seen[h]) continue;
        faces.emplace_back();
        if (rep) rep->push_back(h);
        int x = h;
        do {
            seen[x] = 1;
            faces.back().push_back(S.org[x]);
            x = S.face_next(x);
        } while (x != h);
    }
    return faces;
}
}  // namespace

std::vector<std::pair<int, int>> finite_element_edges(const PlanarGraph& S, int outer) {
    std::vector<std::pair<int, int>> edges = edge_list(S);
    for (const auto& f : element_faces(S, outer))
        for (std::size_t i = 0; i < f.size(); ++i)
            for (std::size_t j = i + 2; j < f.size(); ++j)
                if (!(i == 0 && j + 1 == f.size())) edges.emplace_back(f[i], f[j]);    // diagonals only
    return edges;
}

std::vector<char> separate_finite_element(const PlanarGraph& S, int outer, const std::vector<Cost>& cost_in,
                                          FiniteElementStats* stats) {
    const int n = S.n;
    FiniteElementStats fs;
    fs.n = n;
    std::vector<int> rep;
    const std::vector<std::vector<int>> faces = element_faces(S, outer, &rep);
    fs.elements = static_cast<int>(faces.size());
    // G**: one new vertex in every element with four or more boundary vertices
    PlanarGraph G2 = S;
    std::vector<int> new_vertex(faces.size(), -1);
    for (std::size_t f = 0; f < faces.size(); ++f) {
        fs.k = std::max(fs.k, static_cast<int>(faces[f].size()));
        if (faces[f].size() >= 4) {
            new_vertex[f] = add_vertex_in_face(G2, rep[f]);
            ++fs.new_vertices;
        }
    }
    std::vector<Cost> cost2(G2.n, 0);                               // new vertices cost nothing
    for (int v = 0; v < n; ++v) cost2[v] = cost_in.empty() ? 1 : cost_in[v];
    const std::vector<char> p2 = separate(G2, cost2, Options(), &fs.inner);
    std::vector<char> part(p2.begin(), p2.begin() + n);
    // bad faces: elements with boundary vertices in both A** and B**; put the smaller
    // of the two groups into the separator
    for (std::size_t f = 0; f < faces.size(); ++f) {
        if (new_vertex[f] < 0) continue;
        int na = 0, nb = 0;
        for (int v : faces[f]) {
            na += p2[v] == PART_A;
            nb += p2[v] == PART_B;
        }
        if (na == 0 || nb == 0) continue;
        ++fs.bad_faces;
        const char move = na <= nb ? PART_A : PART_B;
        for (int v : faces[f])
            if (p2[v] == move && part[v] != PART_C) {
                part[v] = PART_C;
                ++fs.moved;
            }
    }
    for (int v = 0; v < n; ++v) ++fs.size[static_cast<int>(part[v])];
    if (stats) *stats = fs;
    return part;
}

// ---------------------------------------------------------------------------
Verdict verify(int n, const std::vector<std::pair<int, int>>& edges, const std::vector<char>& part,
               const std::vector<Cost>& cost, long long alpha_num, long long alpha_den, double bound_coeff) {
    Verdict v;
    v.is_partition = static_cast<int>(part.size()) == n;
    Cost c[3] = {0, 0, 0};
    long long cnt[3] = {0, 0, 0};
    for (int i = 0; v.is_partition && i < n; ++i) {
        if (part[i] < 0 || part[i] > 2) {
            v.is_partition = false;
            break;
        }
        c[static_cast<int>(part[i])] += cost.empty() ? 1 : cost[i];
        ++cnt[static_cast<int>(part[i])];
    }
    if (!v.is_partition) return v;
    v.separated = true;
    for (const auto& e : edges) {
        const char a = part[e.first], b = part[e.second];
        if ((a == PART_A && b == PART_B) || (a == PART_B && b == PART_A)) v.separated = false;
    }
    const Cost W = c[0] + c[1] + c[2];
    v.balanced = alpha_den * c[0] <= alpha_num * W && alpha_den * c[1] <= alpha_num * W;
    v.small = static_cast<double>(cnt[2]) <= bound_coeff * std::sqrt(static_cast<double>(n)) + 1e-9;
    return v;
}

}  // namespace lt
