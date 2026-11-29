#include "generators.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

#include "separator.hpp"

namespace lt {

GeomGraph make_grid(int rows, int cols) {
    GeomGraph g;
    g.n = rows * cols;
    g.x.resize(g.n);
    g.y.resize(g.n);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const int v = r * cols + c;
            g.x[v] = c;
            g.y[v] = r;
            if (c + 1 < cols) g.edges.emplace_back(v, v + 1);
            if (r + 1 < rows) g.edges.emplace_back(v, v + cols);
        }
    return g;
}

GeomGraph make_triangular_grid(int rows, int cols) {
    GeomGraph g = make_grid(rows, cols);
    for (int r = 0; r + 1 < rows; ++r)
        for (int c = 0; c + 1 < cols; ++c) g.edges.emplace_back(r * cols + c, (r + 1) * cols + c + 1);
    return g;
}

GeomGraph make_polar_grid(int rings, int sectors) {
    GeomGraph g;
    g.n = 1 + rings * sectors;
    g.x.assign(g.n, 0.0);
    g.y.assign(g.n, 0.0);
    const double two_pi = 6.283185307179586476925;
    for (int r = 0; r < rings; ++r)
        for (int s = 0; s < sectors; ++s) {
            const int v = 1 + r * sectors + s;
            g.x[v] = (r + 1) * std::cos(two_pi * s / sectors);
            g.y[v] = (r + 1) * std::sin(two_pi * s / sectors);
            if (sectors > 2 || s == 0) g.edges.emplace_back(v, 1 + r * sectors + (s + 1) % sectors);
            g.edges.emplace_back(v, r == 0 ? 0 : v - sectors);
        }
    return g;
}

GeomGraph make_hex_grid(int rows, int cols) {
    // "brick wall" drawing of the honeycomb lattice: a (rows+1) x (2 cols + 2) grid in which
    // only every second vertical edge is present
    const int R = rows + 1, C = 2 * cols + 2;
    GeomGraph g;
    g.n = R * C;
    g.x.resize(g.n);
    g.y.resize(g.n);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            const int v = r * C + c;
            g.x[v] = c;
            g.y[v] = r;
            if (c + 1 < C) g.edges.emplace_back(v, v + 1);
            if (r + 1 < R && (r + c) % 2 == 0) g.edges.emplace_back(v, v + C);
        }
    return g;
}

// ---------------------------------------------------------------------------
// Delaunay triangulation: sweep triangulation of the x-sorted points followed
// by Lawson edge flips; exact integer predicates.
// ---------------------------------------------------------------------------
namespace {
typedef long long i64;
typedef __int128 i128;

struct Pt {
    i64 x, y;
};

i64 cross(const Pt& a, const Pt& b, const Pt& c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

// > 0 iff d lies strictly inside the circumcircle of the counter-clockwise triangle a, b, c
int in_circle(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {
    const i64 ax = a.x - d.x, ay = a.y - d.y, bx = b.x - d.x, by = b.y - d.y, cx = c.x - d.x, cy = c.y - d.y;
    const i128 a2 = static_cast<i128>(ax) * ax + static_cast<i128>(ay) * ay;
    const i128 b2 = static_cast<i128>(bx) * bx + static_cast<i128>(by) * by;
    const i128 c2 = static_cast<i128>(cx) * cx + static_cast<i128>(cy) * cy;
    const i128 det = a2 * (static_cast<i128>(bx) * cy - static_cast<i128>(by) * cx) -
                     b2 * (static_cast<i128>(ax) * cy - static_cast<i128>(ay) * cx) +
                     c2 * (static_cast<i128>(ax) * by - static_cast<i128>(ay) * bx);
    return det > 0 ? 1 : (det < 0 ? -1 : 0);
}
}  // namespace

GeomGraph make_delaunay(int n, std::uint64_t seed) {
    Rng rng(seed);
    const i64 R = 1LL << 22;
    std::vector<Pt> p;
    while (static_cast<int>(p.size()) < n) {
        const int need = n - static_cast<int>(p.size());
        for (int i = 0; i < need; ++i) p.push_back({static_cast<i64>(rng.below(R)), static_cast<i64>(rng.below(R))});
        std::sort(p.begin(), p.end(), [](const Pt& a, const Pt& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
        p.erase(std::unique(p.begin(), p.end(), [](const Pt& a, const Pt& b) { return a.x == b.x && a.y == b.y; }), p.end());
    }
    // --- sweep: connect every new point to all hull vertices it can see ---
    std::vector<std::array<int, 3>> T;       // counter-clockwise triangles
    T.reserve(2 * static_cast<std::size_t>(n));
    std::vector<int> up, lo;
    for (int i = 0; i < n; ++i) {
        while (up.size() >= 2 && cross(p[up[up.size() - 2]], p[up.back()], p[i]) > 0) {
            T.push_back({up[up.size() - 2], up.back(), i});
            up.pop_back();
        }
        while (lo.size() >= 2 && cross(p[lo[lo.size() - 2]], p[lo.back()], p[i]) < 0) {
            T.push_back({lo[lo.size() - 2], i, lo.back()});
            lo.pop_back();
        }
        up.push_back(i);
        lo.push_back(i);
    }
    // --- neighbour triangles: N[3t+i] = triangle across the edge opposite to vertex i ---
    const int nt = static_cast<int>(T.size());
    std::vector<int> N(3 * static_cast<std::size_t>(nt), -1);
    {
        std::vector<std::pair<std::uint64_t, int>> es(3 * static_cast<std::size_t>(nt));
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < 3; ++i) {
                std::uint32_t a = T[t][(i + 1) % 3], b = T[t][(i + 2) % 3];
                if (a > b) std::swap(a, b);
                es[3 * static_cast<std::size_t>(t) + i] = {(static_cast<std::uint64_t>(a) << 32) | b, 3 * t + i};
            }
        std::sort(es.begin(), es.end());
        for (std::size_t j = 0; j + 1 < es.size(); ++j)
            if (es[j].first == es[j + 1].first) {
                N[es[j].second] = es[j + 1].second / 3;
                N[es[j + 1].second] = es[j].second / 3;
            }
    }
    // --- Lawson flips ---
    std::vector<int> stack(3 * static_cast<std::size_t>(nt));
    std::iota(stack.begin(), stack.end(), 0);
    while (!stack.empty()) {
        const int ti = stack.back();
        stack.pop_back();
        const int t = ti / 3, i = ti % 3, u = N[ti];
        if (u < 0) continue;
        int j = 0;
        while (N[3 * u + j] != t) ++j;
        const int A = T[t][i], B = T[t][(i + 1) % 3], C = T[t][(i + 2) % 3], D = T[u][j];
        if (in_circle(p[A], p[B], p[C], p[D]) <= 0) continue;
        // replace the edge BC by AD:  t = (A, B, D),  u = (A, D, C)
        const int nCA = N[3 * t + (i + 1) % 3], nAB = N[3 * t + (i + 2) % 3];
        const int nBD = N[3 * u + (j + 1) % 3], nDC = N[3 * u + (j + 2) % 3];
        T[t] = {A, B, D};
        N[3 * t] = nBD;
        N[3 * t + 1] = u;
        N[3 * t + 2] = nAB;
        T[u] = {A, D, C};
        N[3 * u] = nDC;
        N[3 * u + 1] = nCA;
        N[3 * u + 2] = t;
        if (nBD >= 0)
            for (int q = 0; q < 3; ++q)
                if (N[3 * nBD + q] == u) N[3 * nBD + q] = t;
        if (nCA >= 0)
            for (int q = 0; q < 3; ++q)
                if (N[3 * nCA + q] == t) N[3 * nCA + q] = u;
        stack.push_back(3 * t);
        stack.push_back(3 * t + 2);
        stack.push_back(3 * u);
        stack.push_back(3 * u + 1);
    }
    // --- edges: triangle edges plus the hull chains (they matter only for collinear input) ---
    std::vector<std::uint64_t> keys;
    keys.reserve(3 * static_cast<std::size_t>(nt) + 2 * static_cast<std::size_t>(n));
    auto add = [&](std::uint32_t a, std::uint32_t b) {
        if (a > b) std::swap(a, b);
        keys.push_back((static_cast<std::uint64_t>(a) << 32) | b);
    };
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < 3; ++i) add(T[t][i], T[t][(i + 1) % 3]);
    for (std::size_t i = 0; i + 1 < up.size(); ++i) add(up[i], up[i + 1]);
    for (std::size_t i = 0; i + 1 < lo.size(); ++i) add(lo[i], lo[i + 1]);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    GeomGraph g;
    g.n = n;
    g.x.resize(n);
    g.y.resize(n);
    for (int i = 0; i < n; ++i) {
        g.x[i] = static_cast<double>(p[i].x);
        g.y[i] = static_cast<double>(p[i].y);
    }
    g.edges.reserve(keys.size());
    for (std::uint64_t k : keys) g.edges.emplace_back(static_cast<int>(k >> 32), static_cast<int>(k & 0xffffffffu));
    return g;
}

GeomGraph thin_edges(const GeomGraph& g, double keep, std::uint64_t seed, bool connected) {
    Rng rng(seed);
    GeomGraph out;
    out.n = g.n;
    out.x = g.x;
    out.y = g.y;
    const std::size_t m = g.edges.size();
    std::vector<char> take(m, 0);
    if (connected) {
        std::vector<int> perm(m), uf(g.n);
        std::iota(perm.begin(), perm.end(), 0);
        for (std::size_t i = m; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
        std::iota(uf.begin(), uf.end(), 0);
        auto find = [&](int v) {
            while (uf[v] != v) v = uf[v] = uf[uf[v]];
            return v;
        };
        for (int e : perm) {
            const int a = find(g.edges[e].first), b = find(g.edges[e].second);
            if (a != b) {
                uf[a] = b;
                take[e] = 1;
            }
        }
    }
    for (std::size_t e = 0; e < m; ++e)
        if (take[e] || rng.uniform() < keep) out.edges.push_back(g.edges[e]);
    return out;
}

PlanarGraph embed(const GeomGraph& g) { return embed_from_coordinates(g.n, g.edges, g.x, g.y); }

int outer_half_edge(const PlanarGraph& g, const GeomGraph& geom) {
    std::vector<char> seen(g.num_half_edges(), 0);
    for (int h = 0; h < g.num_half_edges(); ++h) {
        if (seen[h]) continue;
        double area = 0;
        int x = h;
        do {
            seen[x] = 1;
            const int a = g.org[x], b = g.dst(x);
            area += geom.x[a] * geom.y[b] - geom.x[b] * geom.y[a];
            x = g.face_next(x);
        } while (x != h);
        if (area < 0) return h;     // bounded faces are traversed counter-clockwise
    }
    return -1;
}

PlanarGraph make_stacked_triangulation(int n, std::uint64_t seed) {
    Rng rng(seed);
    PlanarGraph g(std::min(n, 3));
    if (n < 2) return g;
    g.reserve_edges(3 * static_cast<std::size_t>(n));
    if (n == 2) {
        g.add_edge(0, -1, 1, -1);
        return g;
    }
    const int h01 = g.add_edge(0, -1, 1, -1);
    const int h12 = g.add_edge(1, h01 ^ 1, 2, -1);
    g.add_edge(2, h12 ^ 1, 0, h01);
    std::vector<int> faces = {h01, h01 ^ 1};      // one half-edge of every (triangular) face
    while (g.n < n) {
        const std::size_t f = rng.below(faces.size());
        const int h0 = faces[f], h1 = g.face_next(h0), h2 = g.face_next(h1);
        add_vertex_in_face(g, h0);
        faces.push_back(h1);                       // h0, h1, h2 now lie in three different faces
        faces.push_back(h2);
    }
    return g;
}

PlanarGraph make_random_tree(int n, std::uint64_t seed) {
    Rng rng(seed);
    PlanarGraph g(n);
    g.reserve_edges(n);
    for (int v = 1; v < n; ++v) {
        const int u = static_cast<int>(rng.below(v));
        int after = g.first[u];
        if (after >= 0)                             // random position in the rotation of u
            for (std::uint64_t k = rng.below(4); k > 0; --k) after = g.cw[after];
        g.add_edge(u, after, v, -1);
    }
    return g;
}

PlanarGraph shuffle_labels(const PlanarGraph& g, std::uint64_t seed, std::vector<int>* perm_out) {
    Rng rng(seed);
    std::vector<int> perm(g.n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = g.n; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
    PlanarGraph s = g;
    for (int& o : s.org) o = perm[o];
    for (int v = 0; v < g.n; ++v) s.first[perm[v]] = g.first[v];
    if (perm_out) *perm_out = perm;
    return s;
}

}  // namespace lt
