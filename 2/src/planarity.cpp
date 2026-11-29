#include "planarity.hpp"

#include <algorithm>

namespace lt {

namespace {

struct Interval {
    int low = -1, high = -1;              // oriented edges (indices), -1 = none
    bool empty() const { return low < 0 && high < 0; }
};

struct ConflictPair {
    Interval L, R;
};

struct LRPlanarity {
    int n, m;
    // undirected adjacency (CSR): neighbours and edge indices
    std::vector<int> adj_start, adj_w, adj_e;
    // orientation (phase 1)
    std::vector<int> height, parent_edge, from, to, lowpt, lowpt2, nesting_depth, roots;
    // outgoing oriented edges of every vertex, ordered by nesting depth
    std::vector<int> out_start, out_e;
    // testing (phase 2)
    std::vector<int> ref, lowpt_edge, stack_bottom;
    std::vector<signed char> side;
    std::vector<ConflictPair> S;
    // embedding (phase 3)
    std::vector<int> cw, ccw, first, left_ref, right_ref;

    LRPlanarity(int n_, const std::vector<std::pair<int, int>>& edges) : n(n_), m(static_cast<int>(edges.size())) {
        adj_start.assign(n + 1, 0);
        for (const auto& e : edges) {
            ++adj_start[e.first + 1];
            ++adj_start[e.second + 1];
        }
        for (int v = 0; v < n; ++v) adj_start[v + 1] += adj_start[v];
        adj_w.resize(2 * static_cast<std::size_t>(m));
        adj_e.resize(2 * static_cast<std::size_t>(m));
        std::vector<int> pos(adj_start.begin(), adj_start.end() - 1);
        for (int i = 0; i < m; ++i) {
            const int u = edges[i].first, v = edges[i].second;
            adj_w[pos[u]] = v;
            adj_e[pos[u]++] = i;
            adj_w[pos[v]] = u;
            adj_e[pos[v]++] = i;
        }
    }

    // ---- phase 1: DFS orientation, lowpoints, nesting depth ----
    void orient() {
        height.assign(n, -1);
        parent_edge.assign(n, -1);
        from.assign(m, -1);
        to.assign(m, -1);
        lowpt.assign(m, 0);
        lowpt2.assign(m, 0);
        nesting_depth.assign(m, 0);
        std::vector<int> ind(adj_start.begin(), adj_start.end() - 1);
        std::vector<char> skip_init(m, 0);
        std::vector<int> stack;
        for (int r = 0; r < n; ++r) {
            if (height[r] >= 0) continue;
            height[r] = 0;
            roots.push_back(r);
            stack.push_back(r);
            while (!stack.empty()) {
                const int v = stack.back();
                stack.pop_back();
                const int e = parent_edge[v];
                while (ind[v] < adj_start[v + 1]) {
                    const int w = adj_w[ind[v]], vw = adj_e[ind[v]];
                    if (!skip_init[vw]) {
                        if (from[vw] >= 0) {          // already oriented
                            ++ind[v];
                            continue;
                        }
                        from[vw] = v;
                        to[vw] = w;
                        lowpt[vw] = lowpt2[vw] = height[v];
                        if (height[w] < 0) {          // tree edge
                            parent_edge[w] = vw;
                            height[w] = height[v] + 1;
                            stack.push_back(v);       // come back to v after w
                            stack.push_back(w);
                            skip_init[vw] = 1;
                            break;
                        }
                        lowpt[vw] = height[w];        // back edge
                    }
                    nesting_depth[vw] = 2 * lowpt[vw] + (lowpt2[vw] < height[v] ? 1 : 0);   // +1: chordal
                    if (e >= 0) {                     // update the lowpoints of the parent edge
                        if (lowpt[vw] < lowpt[e]) {
                            lowpt2[e] = std::min(lowpt[e], lowpt2[vw]);
                            lowpt[e] = lowpt[vw];
                        } else if (lowpt[vw] > lowpt[e]) {
                            lowpt2[e] = std::min(lowpt2[e], lowpt[vw]);
                        } else {
                            lowpt2[e] = std::min(lowpt2[e], lowpt2[vw]);
                        }
                    }
                    ++ind[v];
                }
            }
        }
    }

    // outgoing edges of every vertex sorted by key[e] (bucket sort, keys in [lo, hi])
    void sort_out_edges(const std::vector<int>& key, int lo, int hi) {
        std::vector<int> cnt(static_cast<std::size_t>(hi - lo) + 2, 0);
        for (int e = 0; e < m; ++e) ++cnt[key[e] - lo + 1];
        for (std::size_t i = 1; i < cnt.size(); ++i) cnt[i] += cnt[i - 1];
        std::vector<int> sorted(m);
        for (int e = 0; e < m; ++e) sorted[cnt[key[e] - lo]++] = e;
        out_start.assign(n + 1, 0);
        for (int e = 0; e < m; ++e) ++out_start[from[e] + 1];
        for (int v = 0; v < n; ++v) out_start[v + 1] += out_start[v];
        out_e.resize(m);
        std::vector<int> pos(out_start.begin(), out_start.end() - 1);
        for (int e : sorted) out_e[pos[from[e]]++] = e;
    }

    // ---- phase 2: testing ----
    bool conflicting(const Interval& i, int b) const { return !i.empty() && lowpt[i.high] > lowpt[b]; }
    int lowest(const ConflictPair& p) const {
        if (p.L.empty()) return lowpt[p.R.low];
        if (p.R.empty()) return lowpt[p.L.low];
        return std::min(lowpt[p.L.low], lowpt[p.R.low]);
    }

    bool add_constraints(int ei, int e) {
        ConflictPair P;
        // merge the return edges of e_i into P.R
        while (true) {
            ConflictPair Q = S.back();
            S.pop_back();
            if (!Q.L.empty()) std::swap(Q.L, Q.R);
            if (!Q.L.empty()) return false;                 // not planar
            if (lowpt[Q.R.low] > lowpt[e]) {                // merge intervals
                if (P.R.empty())
                    P.R = Q.R;                              // topmost interval
                else
                    ref[P.R.low] = Q.R.high;
                P.R.low = Q.R.low;
            } else {                                        // align
                ref[Q.R.low] = lowpt_edge[e];
            }
            if (static_cast<int>(S.size()) == stack_bottom[ei]) break;
        }
        // merge the conflicting return edges of e_1, ..., e_{i-1} into P.L
        while (!S.empty() && (conflicting(S.back().L, ei) || conflicting(S.back().R, ei))) {
            ConflictPair Q = S.back();
            S.pop_back();
            if (conflicting(Q.R, ei)) std::swap(Q.L, Q.R);
            if (conflicting(Q.R, ei)) return false;         // not planar
            // merge the interval below lowpt(e_i) into P.R
            ref[P.R.low] = Q.R.high;
            if (Q.R.low >= 0) P.R.low = Q.R.low;
            if (P.L.empty())
                P.L = Q.L;                                  // topmost interval
            else
                ref[P.L.low] = Q.L.high;
            P.L.low = Q.L.low;
        }
        if (!(P.L.empty() && P.R.empty())) S.push_back(P);
        return true;
    }

    void remove_back_edges(int e) {
        const int u = from[e];
        // drop the conflict pairs all of whose back edges end at the parent u
        while (!S.empty() && lowest(S.back()) == height[u]) {
            const ConflictPair P = S.back();
            S.pop_back();
            if (P.L.low >= 0) side[P.L.low] = -1;
        }
        if (!S.empty()) {                                   // one more conflict pair to consider
            ConflictPair P = S.back();
            S.pop_back();
            while (P.L.high >= 0 && to[P.L.high] == u) P.L.high = ref[P.L.high];     // trim left interval
            if (P.L.high < 0 && P.L.low >= 0) {             // just emptied
                ref[P.L.low] = P.R.low;
                side[P.L.low] = -1;
                P.L.low = -1;
            }
            while (P.R.high >= 0 && to[P.R.high] == u) P.R.high = ref[P.R.high];     // trim right interval
            if (P.R.high < 0 && P.R.low >= 0) {             // just emptied
                ref[P.R.low] = P.L.low;
                side[P.R.low] = -1;
                P.R.low = -1;
            }
            S.push_back(P);
        }
        // the side of e is the side of a highest return edge
        if (lowpt[e] < height[u]) {                         // e has a return edge
            const int hl = S.back().L.high, hr = S.back().R.high;
            if (hl >= 0 && (hr < 0 || lowpt[hl] > lowpt[hr]))
                ref[e] = hl;
            else
                ref[e] = hr;
        }
    }

    bool test() {
        ref.assign(m, -1);
        lowpt_edge.assign(m, -1);
        stack_bottom.assign(m, 0);
        side.assign(m, 1);
        std::vector<int> ind(out_start.begin(), out_start.end() - 1);
        std::vector<char> skip_init(m, 0);
        std::vector<int> stack;
        for (int r : roots) {
            stack.push_back(r);
            while (!stack.empty()) {
                const int v = stack.back();
                stack.pop_back();
                const int e = parent_edge[v];
                bool skip_final = false;
                while (ind[v] < out_start[v + 1]) {
                    const int ei = out_e[ind[v]], w = to[ei];
                    if (!skip_init[ei]) {
                        stack_bottom[ei] = static_cast<int>(S.size());
                        if (ei == parent_edge[w]) {         // tree edge
                            stack.push_back(v);
                            stack.push_back(w);
                            skip_init[ei] = 1;
                            skip_final = true;
                            break;
                        }
                        lowpt_edge[ei] = ei;                // back edge
                        ConflictPair p;
                        p.R.low = p.R.high = ei;
                        S.push_back(p);
                    }
                    if (lowpt[ei] < height[v]) {            // integrate the new return edges
                        if (ind[v] == out_start[v]) {       // e_1: e inherits its lowest return edge
                            lowpt_edge[e] = lowpt_edge[ei];
                        } else if (!add_constraints(ei, e)) {
                            return false;
                        }
                    }
                    ++ind[v];
                }
                if (!skip_final && e >= 0) remove_back_edges(e);
            }
        }
        return true;
    }

    // ---- phase 3: embedding ----
    int sign(int e0, std::vector<int>& old_ref, std::vector<int>& stack) {
        stack.push_back(e0);
        while (!stack.empty()) {
            const int e = stack.back();
            stack.pop_back();
            if (ref[e] >= 0) {
                stack.push_back(e);                         // come back after ref[e] is resolved
                stack.push_back(ref[e]);
                old_ref[e] = ref[e];
                ref[e] = -1;
            } else if (old_ref[e] >= 0) {
                side[e] = static_cast<signed char>(side[e] * side[old_ref[e]]);
                old_ref[e] = -1;
            }
        }
        return side[e0];
    }

    // half-edge of edge e leaving vertex v
    int half(int e, int v) const { return from[e] == v ? 2 * e : 2 * e + 1; }

    void add_cw(int v, int h, int reference) {              // h becomes the clockwise successor of reference
        if (reference < 0) {
            cw[h] = ccw[h] = h;
            first[v] = h;
            return;
        }
        const int nxt = cw[reference];
        cw[reference] = h;
        cw[h] = nxt;
        ccw[nxt] = h;
        ccw[h] = reference;
    }
    void add_ccw(int v, int h, int reference) {             // h becomes the counter-clockwise successor of reference
        if (reference < 0) {
            cw[h] = ccw[h] = h;
            first[v] = h;
            return;
        }
        add_cw(v, h, ccw[reference]);
        if (reference == first[v]) first[v] = h;
    }

    void embed(PlanarGraph& out) {
        std::vector<int> old_ref(m, -1), stack;
        std::vector<int> signed_depth(m);
        for (int e = 0; e < m; ++e) signed_depth[e] = sign(e, old_ref, stack) * nesting_depth[e];
        sort_out_edges(signed_depth, -(2 * n + 1), 2 * n + 1);
        cw.assign(2 * static_cast<std::size_t>(m), -1);
        ccw.assign(2 * static_cast<std::size_t>(m), -1);
        first.assign(n, -1);
        for (int v = 0; v < n; ++v) {
            int previous = -1;
            for (int i = out_start[v]; i < out_start[v + 1]; ++i) {
                add_cw(v, 2 * out_e[i], previous);
                previous = 2 * out_e[i];
            }
        }
        left_ref.assign(n, -1);
        right_ref.assign(n, -1);
        std::vector<int> ind(out_start.begin(), out_start.end() - 1);
        for (int r : roots) {
            stack.push_back(r);
            while (!stack.empty()) {
                const int v = stack.back();
                stack.pop_back();
                while (ind[v] < out_start[v + 1]) {
                    const int ei = out_e[ind[v]++], w = to[ei];
                    if (ei == parent_edge[w]) {             // tree edge: the half-edge w -> v comes first at w
                        add_ccw(w, 2 * ei + 1, first[w]);
                        left_ref[v] = right_ref[v] = 2 * ei;
                        stack.push_back(v);
                        stack.push_back(w);
                        break;
                    }
                    if (side[ei] == 1) {                    // back edge v -> w: place w -> v next to the tree edge
                        add_cw(w, 2 * ei + 1, right_ref[w]);
                    } else {
                        add_ccw(w, 2 * ei + 1, left_ref[w]);
                        left_ref[w] = 2 * ei + 1;
                    }
                }
            }
        }
        out = PlanarGraph(n);
        out.org.resize(2 * static_cast<std::size_t>(m));
        for (int e = 0; e < m; ++e) {
            out.org[2 * e] = from[e];
            out.org[2 * e + 1] = to[e];
        }
        out.cw = cw;
        out.ccw = ccw;
        out.first = first;
    }
};

}  // namespace

bool planar_embedding(int n, const std::vector<std::pair<int, int>>& edges, PlanarGraph& out) {
    const long long m = static_cast<long long>(edges.size());
    if (n > 2 && m > 3LL * n - 6) return false;
    LRPlanarity lr(n, edges);
    lr.orient();
    lr.sort_out_edges(lr.nesting_depth, 0, 2 * n + 1);
    if (!lr.test()) return false;
    lr.embed(out);
    return true;
}

}  // namespace lt
