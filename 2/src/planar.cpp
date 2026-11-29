#include "planar.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace lt {

namespace {
// link the half-edges listed in `hs` (all with the same origin) into a rotation, in the given order
void link_rotation(PlanarGraph& g, int v, const std::vector<int>& hs) {
    if (hs.empty()) {
        g.first[v] = -1;
        return;
    }
    g.first[v] = hs[0];
    for (std::size_t i = 0; i < hs.size(); ++i) {
        int a = hs[i], b = hs[(i + 1) % hs.size()];
        g.cw[a] = b;
        g.ccw[b] = a;
    }
}
}  // namespace

PlanarGraph embed_from_coordinates(int n, const std::vector<std::pair<int, int>>& edges,
                                   const std::vector<double>& x, const std::vector<double>& y) {
    PlanarGraph g(n);
    const int m = static_cast<int>(edges.size());
    g.org.resize(2 * m);
    g.cw.resize(2 * m);
    g.ccw.resize(2 * m);
    std::vector<int> deg(n + 1, 0);
    for (int e = 0; e < m; ++e) {
        g.org[2 * e] = edges[e].first;
        g.org[2 * e + 1] = edges[e].second;
        ++deg[edges[e].first + 1];
        ++deg[edges[e].second + 1];
    }
    std::partial_sum(deg.begin(), deg.end(), deg.begin());
    std::vector<int> inc(2 * m), pos(deg.begin(), deg.end() - 1);
    for (int h = 0; h < 2 * m; ++h) inc[pos[g.org[h]]++] = h;
    std::vector<double> ang(2 * m);
    for (int h = 0; h < 2 * m; ++h) {
        int u = g.org[h], v = g.org[h ^ 1];
        ang[h] = std::atan2(y[v] - y[u], x[v] - x[u]);
    }
    std::vector<int> hs;
    for (int v = 0; v < n; ++v) {
        hs.assign(inc.begin() + deg[v], inc.begin() + deg[v + 1]);
        // clockwise = decreasing polar angle
        std::sort(hs.begin(), hs.end(), [&](int a, int b) { return ang[a] > ang[b]; });
        link_rotation(g, v, hs);
    }
    return g;
}

PlanarGraph embed_from_rotations(const std::vector<std::vector<int>>& rot) {
    const int n = static_cast<int>(rot.size());
    PlanarGraph g(n);
    std::unordered_map<std::uint64_t, int> id;   // (min,max) -> edge index
    auto key = [](int a, int b) {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint32_t>(b);
    };
    std::vector<std::vector<int>> hs(n);
    for (int v = 0; v < n; ++v) {
        for (int w : rot[v]) {
            auto it = id.find(key(v, w));
            int e;
            if (it == id.end()) {
                e = static_cast<int>(g.org.size() / 2);
                id.emplace(key(v, w), e);
                g.org.push_back(std::min(v, w));
                g.org.push_back(std::max(v, w));
                g.cw.push_back(0);
                g.cw.push_back(0);
                g.ccw.push_back(0);
                g.ccw.push_back(0);
            } else {
                e = it->second;
            }
            hs[v].push_back(v < w ? 2 * e : 2 * e + 1);
        }
    }
    for (int v = 0; v < n; ++v) link_rotation(g, v, hs[v]);
    return g;
}

int count_faces(const PlanarGraph& g) {
    const int H = g.num_half_edges();
    std::vector<char> seen(H, 0);
    int faces = 0;
    for (int h = 0; h < H; ++h) {
        if (seen[h]) continue;
        ++faces;
        int x = h;
        do {
            seen[x] = 1;
            x = g.face_next(x);
        } while (x != h);
    }
    return faces;
}

int count_components(const PlanarGraph& g) {
    std::vector<char> seen(g.n, 0);
    std::vector<int> stack;
    int comps = 0;
    for (int s = 0; s < g.n; ++s) {
        if (seen[s]) continue;
        ++comps;
        seen[s] = 1;
        stack.push_back(s);
        while (!stack.empty()) {
            int v = stack.back();
            stack.pop_back();
            int h = g.first[v];
            if (h < 0) continue;
            do {
                int w = g.dst(h);
                if (!seen[w]) {
                    seen[w] = 1;
                    stack.push_back(w);
                }
                h = g.cw[h];
            } while (h != g.first[v]);
        }
    }
    return comps;
}

bool is_planar_embedding(const PlanarGraph& g) {
    // Every component with at least one edge satisfies V_c - E_c + F_c = 2; an
    // isolated vertex has V_c = 1, E_c = 0 and no face found by the traversal.
    int isolated = 0;
    for (int v = 0; v < g.n; ++v) isolated += g.first[v] < 0;
    int comps = count_components(g) - isolated;
    return (g.n - isolated) - g.num_edges() + count_faces(g) == 2 * comps;
}

std::string check_structure(const PlanarGraph& g) {
    const int H = g.num_half_edges();
    if (static_cast<int>(g.cw.size()) != H || static_cast<int>(g.ccw.size()) != H) return "pointer arrays have wrong size";
    std::vector<int> cnt(g.n, 0);
    for (int h = 0; h < H; ++h) {
        if (g.org[h] < 0 || g.org[h] >= g.n) return "bad endpoint";
        if (g.org[h] == g.org[h ^ 1]) return "self-loop";
        if (g.cw[h] < 0 || g.cw[h] >= H || g.org[g.cw[h]] != g.org[h]) return "cw pointer leaves the vertex";
        if (g.ccw[g.cw[h]] != h) return "cw / ccw pointers are not inverse";
        ++cnt[g.org[h]];
    }
    for (int v = 0; v < g.n; ++v) {
        if ((g.first[v] < 0) != (cnt[v] == 0)) return "first[] inconsistent";
        if (g.first[v] >= 0 && (g.org[g.first[v]] != v || g.degree(v) != cnt[v])) return "rotation is not a single cycle";
    }
    return "";
}

std::vector<std::pair<int, int>> edge_list(const PlanarGraph& g) {
    std::vector<std::pair<int, int>> e(g.num_edges());
    for (int i = 0; i < g.num_edges(); ++i) e[i] = {g.org[2 * i], g.org[2 * i + 1]};
    return e;
}

PlanarGraph induced_subgraph(const PlanarGraph& g, const std::vector<char>& keep, std::vector<int>& new_id) {
    new_id.assign(g.n, -1);
    int k = 0;
    for (int v = 0; v < g.n; ++v)
        if (keep[v]) new_id[v] = k++;
    PlanarGraph s(k);
    const int H = g.num_half_edges();
    std::vector<int> map(H, -1);
    int m = 0;
    for (int e = 0; e < H / 2; ++e)
        if (keep[g.org[2 * e]] && keep[g.org[2 * e + 1]]) {
            map[2 * e] = 2 * m;
            map[2 * e + 1] = 2 * m + 1;
            ++m;
        }
    s.org.resize(2 * m);
    s.cw.resize(2 * m);
    s.ccw.resize(2 * m);
    for (int v = 0; v < g.n; ++v) {
        if (!keep[v] || g.first[v] < 0) continue;
        int prev = -1, firsth = -1, h = g.first[v];
        do {
            int nh = map[h];
            if (nh >= 0) {
                s.org[nh] = new_id[v];
                if (prev < 0) {
                    firsth = nh;
                } else {
                    s.cw[prev] = nh;
                    s.ccw[nh] = prev;
                }
                prev = nh;
            }
            h = g.cw[h];
        } while (h != g.first[v]);
        if (firsth >= 0) {
            s.cw[prev] = firsth;
            s.ccw[firsth] = prev;
            s.first[new_id[v]] = firsth;
        }
    }
    return s;
}

}  // namespace lt
