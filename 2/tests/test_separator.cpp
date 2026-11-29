// Tests of the planar separator implementation.
//   ./test_separator [number of random graphs per family, default 400]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

#include "generators.hpp"
#include "planar.hpp"
#ifndef LT_NO_PLANARITY
#include "planarity.hpp"
#endif
#include "separator.hpp"

using namespace lt;

static int failures = 0;
#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

static const double TWO_SQRT2 = 2.0 * std::sqrt(2.0);

// ---------------------------------------------------------------------------
static void test_fig5_structure() {
    // Fig. 5 of the paper: K4 drawn as a triangle 1, 2, 3 with vertex 4 in the middle
    GeomGraph g;
    g.n = 4;
    g.x = {0, 2, -2, 0};
    g.y = {3, 0, 0, 1};
    g.edges = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};      // e1 .. e6 of the figure
    PlanarGraph p = embed(g);
    CHECK(check_structure(p).empty());
    CHECK(is_planar_embedding(p));
    CHECK(count_faces(p) == 4);
    // "edges immediately clockwise / counter-clockwise around each endpoint" (table of Fig. 5):
    // around vertex 1 the clockwise order is e1 (to 2), e3 (to 4), e2 (to 3)
    CHECK(p.dst(p.cw[0]) == 3 && p.dst(p.cw[p.cw[0]]) == 2 && p.cw[p.cw[p.cw[0]]] == 0);
    // a non-planar rotation system must be detected: swap two neighbours at one vertex
    std::vector<std::vector<int>> rot = {{1, 3, 2}, {2, 3, 0}, {0, 3, 1}, {0, 1, 2}};
    CHECK(is_planar_embedding(embed_from_rotations(rot)));
    std::swap(rot[3][0], rot[3][1]);
    CHECK(!is_planar_embedding(embed_from_rotations(rot)));
    std::printf("Fig. 5 data structure: ok\n");
}

static void test_fig6_shrink() {
    // Fig. 6 of the paper: the subtree {1, 2, 3} (root 1) is shrunk to one vertex
    GeomGraph g;
    g.n = 6;                                  // vertex i of the figure is index i - 1
    g.x = {0, -1, 1, -4, 4, 0};
    g.y = {1, 2, 2, 0, 0, 3};
    g.edges = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 3}, {1, 5}, {1, 2}, {2, 5}, {2, 4}, {3, 4}, {3, 5}, {4, 5}};
    PlanarGraph p = embed(g);
    CHECK(is_planar_embedding(p));
    std::vector<char> in_tree = {1, 1, 1, 0, 0, 0};
    std::vector<int> par(6, -1);
    for (int h = 0; h < p.num_half_edges(); ++h)
        if ((p.org[h] == 1 || p.org[h] == 2) && p.dst(h) == 0) par[p.org[h]] = h;
    std::vector<int> hid = {-1, -1, -1, 1, 2, 3}, verts = {-1, 3, 4, 5}, x_edge, map;
    PlanarGraph h = shrink_tree(p, 0, in_tree, par, hid, verts, x_edge, map);
    CHECK(h.n == 4 && h.num_edges() == 6);    // Fig. 6(c): K4 on the vertices 0, 4, 5, 6
    CHECK(check_structure(h).empty());
    CHECK(is_planar_embedding(h));
    // edges scanned clockwise around the tree: (1,4), (2,4)x, (2,6), (2,3)x, (3,2)x, (3,6)x, (3,5), (1,5)x
    // -> the rotation of the new vertex is 4, 6, 5 (up to a cyclic shift)
    std::vector<int> rot;
    int e = h.first[0];
    do {
        rot.push_back(verts[h.dst(e)] + 1);
        e = h.cw[e];
    } while (e != h.first[0]);
    std::rotate(rot.begin(), std::find(rot.begin(), rot.end(), 4), rot.end());
    CHECK((rot == std::vector<int>{4, 6, 5}));
    std::printf("Fig. 6 shrinking example: rotation of the new vertex = %d %d %d: ok\n", rot[0], rot[1], rot[2]);
}

// ---------------------------------------------------------------------------
struct Instance {
    PlanarGraph g;
    std::string family;
};

static Instance random_instance(int family, Rng& rng, int max_n) {
    Instance in;
    const int a = 1 + static_cast<int>(rng.below(18)), b = 1 + static_cast<int>(rng.below(18));
    const int n = 1 + static_cast<int>(rng.below(max_n));
    const std::uint64_t seed = rng.next();
    switch (family) {
        case 0: in.family = "grid"; in.g = embed(make_grid(a, b)); break;
        case 1: in.family = "triangular grid"; in.g = embed(make_triangular_grid(a + 1, b + 1)); break;
        case 2: in.family = "polar grid"; in.g = embed(make_polar_grid(a, 3 + b)); break;
        case 3: in.family = "hexagonal grid"; in.g = embed(make_hex_grid(a, b)); break;
        case 4: in.family = "Delaunay"; in.g = embed(make_delaunay(n + 2, seed)); break;
        case 5: in.family = "Delaunay, 50% edges, connected"; in.g = embed(thin_edges(make_delaunay(n + 2, seed), 0.5, seed + 1, true)); break;
        case 6: in.family = "Delaunay, 35% edges, disconnected"; in.g = embed(thin_edges(make_delaunay(n + 2, seed), 0.35, seed + 1, false)); break;
        case 7: in.family = "stacked triangulation"; in.g = make_stacked_triangulation(n, seed); break;
        case 8: in.family = "random tree"; in.g = make_random_tree(n, seed); break;
        case 9: in.family = "grid, 60% edges"; in.g = embed(thin_edges(make_grid(a + 1, b + 1), 0.6, seed, false)); break;
        default: in.family = "tiny"; in.g = make_stacked_triangulation(1 + static_cast<int>(rng.below(6)), seed); break;
    }
    in.g = shuffle_labels(in.g, rng.next());
    return in;
}

static std::vector<Cost> random_costs(int n, int mode, Rng& rng) {
    std::vector<Cost> c;
    if (mode == 0) return c;                                   // unit costs
    c.resize(n);
    for (int v = 0; v < n; ++v) c[v] = mode == 2 ? static_cast<Cost>(rng.below(4) == 0) * (1 + rng.below(5)) : rng.below(11);
    if (mode == 3 && n > 0) {                                  // one vertex heavier than everything else together
        Cost s = 0;
        for (Cost x : c) s += x;
        c[rng.below(n)] += s + 1;
    }
    if (mode == 4 && n > 0) {                                  // a few very heavy vertices
        for (int i = 0; i < 3; ++i) c[rng.below(n)] += 40 * (1 + rng.below(n));
    }
    return c;
}

static void test_triangulation(int reps) {
    Rng rng(11);
    int tested = 0;
    for (int it = 0; it < reps; ++it)
        for (int fam = 0; fam < 10; ++fam) {
            Instance in = random_instance(fam, rng, 150);
            if (count_components(in.g) != 1 || in.g.n < 3) continue;
            PlanarGraph t = in.g;
            triangulate(t);
            ++tested;
            CHECK(check_structure(t).empty());
            CHECK(is_planar_embedding(t));
            CHECK(t.num_edges() == 3 * t.n - 6);
            bool tri = true;
            for (int h = 0; h < t.num_half_edges(); ++h) tri = tri && t.face_next(t.face_next(t.face_next(h))) == h;
            CHECK(tri);
        }
    std::printf("triangulation (Step 7): %d connected planar graphs -> all faces triangles, 3n-6 edges, planar: ok\n", tested);
}

static void test_separator(int reps) {
    Rng rng(2024);
    std::map<int, long long> cases;
    long long tested = 0, steps[3] = {0, 0, 0};
    double worst_ratio = 0;
    int worst_n = 0, worst_c = 0;
    for (int it = 0; it < reps; ++it)
        for (int fam = 0; fam <= 10; ++fam)
            for (int mode = 0; mode < 5; ++mode) {
                Instance in = random_instance(fam, rng, 400);
                const int n = in.g.n;
                if (!check_structure(in.g).empty() || !is_planar_embedding(in.g)) {
                    std::printf("  generator produced a bad embedding (%s)\n", in.family.c_str());
                    ++failures;
                    continue;
                }
                const std::vector<Cost> cost = random_costs(n, mode, rng);
                Options opt;
                opt.check = true;
                opt.root = n > 0 && rng.below(2) ? static_cast<int>(rng.below(n)) : -1;
                Stats st;
                std::vector<char> part;
                try {
                    part = separate(in.g, cost, opt, &st);
                } catch (const std::exception& e) {
                    std::printf("  exception on %s (n = %d, costs %d): %s\n", in.family.c_str(), n, mode, e.what());
                    ++failures;
                    continue;
                }
                const Verdict v = verify(n, edge_list(in.g), part, cost, 2, 3, TWO_SQRT2);
                if (!v.ok()) {
                    std::printf("  bad partition on %s (n = %d, costs %d): partition %d separated %d balanced %d small %d\n",
                                in.family.c_str(), n, mode, v.is_partition, v.separated, v.balanced, v.small);
                    ++failures;
                }
                ++tested;
                ++cases[st.case_used];
                steps[0] += st.step9_case2;
                steps[1] += st.step9_case3b;
                steps[2] += st.step9_case3c;
                if (n > 0 && st.size[2] / std::sqrt(static_cast<double>(n)) > worst_ratio) {
                    worst_ratio = st.size[2] / std::sqrt(static_cast<double>(n));
                    worst_n = n;
                    worst_c = st.size[2];
                }
            }
    std::printf("Theorem 4 / Corollary 2: %lld random planar graphs with unit and random costs: ok\n", tested);
    std::printf("   proof cases used: components only %lld, two levels %lld, levels + cycle %lld, heavy vertex %lld\n",
                cases[0], cases[1], cases[2], cases[3]);
    std::printf("   Step 9 improvement steps by case of Lemma 2: case 2: %lld, case 3b: %lld, case 3c: %lld\n", steps[0],
                steps[1], steps[2]);
    std::printf("   largest |C| / sqrt(n) = %.3f  (|C| = %d, n = %d; bound 2 sqrt 2 = %.3f)\n", worst_ratio, worst_c, worst_n,
                TWO_SQRT2);
    CHECK(cases[1] > 0 && cases[2] > 0 && cases[3] > 0 && cases[0] > 0);
    CHECK(steps[0] > 0 && steps[1] > 0 && steps[2] > 0);
}

static void test_half(int reps) {
    Rng rng(77);
    const double coeff = TWO_SQRT2 / (1.0 - std::sqrt(2.0 / 3.0));
    long long tested = 0;
    double worst = 0;
    for (int it = 0; it < reps; ++it)
        for (int fam = 0; fam <= 10; ++fam) {
            Instance in = random_instance(fam, rng, 400);
            const std::vector<Cost> cost = random_costs(in.g.n, static_cast<int>(rng.below(3)), rng);
            HalfStats hs;
            const std::vector<char> part = separate_half(in.g, cost, &hs);
            const Verdict v = verify(in.g.n, edge_list(in.g), part, cost, 1, 2, coeff);
            if (!v.ok()) {
                std::printf("  Corollary 3 violated on %s (n = %d): separated %d balanced %d small %d\n", in.family.c_str(),
                            in.g.n, v.separated, v.balanced, v.small);
                ++failures;
            }
            ++tested;
            if (in.g.n > 0) worst = std::max(worst, hs.size[2] / std::sqrt(static_cast<double>(in.g.n)));
        }
    std::printf("Corollary 3 (halves): %lld graphs: ok, largest |C| / sqrt(n) = %.3f (bound %.3f)\n", tested, worst, coeff);
}

static void test_finite_element(int reps) {
    Rng rng(5);
    long long tested = 0;
    double worst = 0;
    for (int it = 0; it < reps; ++it)
        for (int fam = 0; fam < 4; ++fam) {
            const int a = 2 + static_cast<int>(rng.below(14)), b = 2 + static_cast<int>(rng.below(14));
            GeomGraph geom = fam == 0 ? make_grid(a, b) : fam == 1 ? make_hex_grid(a, b) : fam == 2 ? make_polar_grid(a, 3 + b)
                                                                                           : make_triangular_grid(a, b);
            PlanarGraph skel = embed(geom);
            const int outer = rng.below(4) == 0 ? -1 : outer_half_edge(skel, geom);
            const std::vector<Cost> cost = random_costs(skel.n, static_cast<int>(rng.below(3)), rng);
            FiniteElementStats fs;
            const std::vector<char> part = separate_finite_element(skel, outer, cost, &fs);
            const double coeff = 4.0 * (fs.k / 2);
            const Verdict v = verify(skel.n, finite_element_edges(skel, outer), part, cost, 2, 3, coeff);
            if (!v.ok()) {
                std::printf("  Theorem 5 violated (family %d, n = %d, k = %d): separated %d balanced %d small %d\n", fam, skel.n,
                            fs.k, v.separated, v.balanced, v.small);
                ++failures;
            }
            ++tested;
            worst = std::max(worst, fs.size[2] / (coeff * std::sqrt(static_cast<double>(skel.n))));
        }
    std::printf("Theorem 5 (finite element graphs): %lld graphs: ok, largest |C| / (4 floor(k/2) sqrt(n)) = %.3f\n", tested, worst);
}

static void test_delaunay() {
    // empty-circumcircle property, checked by brute force on small point sets
    int tested = 0;
    for (int n : {3, 4, 5, 8, 20, 60, 150}) {
        for (std::uint64_t seed = 1; seed <= 20; ++seed) {
            GeomGraph g = make_delaunay(n, seed * 7919 + n);
            PlanarGraph p = embed(g);
            CHECK(is_planar_embedding(p));
            const int outer = outer_half_edge(p, g);
            std::vector<char> is_outer(p.num_half_edges(), 0);
            int x = outer;
            do {
                is_outer[x] = 1;
                x = p.face_next(x);
            } while (x != outer);
            bool ok = true;
            for (int h = 0; h < p.num_half_edges() && ok; ++h) {
                if (is_outer[h]) continue;
                const int a = p.org[h], b = p.dst(h), c = p.dst(p.face_next(h));
                ok = ok && p.face_next(p.face_next(p.face_next(h))) == h;          // bounded faces are triangles
                // circumcircle of (a, b, c) contains no other point (long double is exact enough here)
                const long double ax = g.x[a], ay = g.y[a], bx = g.x[b], by = g.y[b], cx = g.x[c], cy = g.y[c];
                const long double d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
                const long double ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d;
                const long double uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d;
                const long double r2 = (ax - ux) * (ax - ux) + (ay - uy) * (ay - uy);
                for (int q = 0; q < n; ++q) {
                    if (q == a || q == b || q == c) continue;
                    const long double d2 = (g.x[q] - ux) * (g.x[q] - ux) + (g.y[q] - uy) * (g.y[q] - uy);
                    if (d2 < r2 * (1 - 1e-12L)) ok = false;
                }
            }
            CHECK(ok);
            ++tested;
        }
    }
    GeomGraph big = make_delaunay(200000, 3);
    PlanarGraph p = embed(big);
    CHECK(is_planar_embedding(p));
    CHECK(p.num_edges() <= 3 * p.n - 6 && p.num_edges() >= 3 * p.n - 6 - 2000);
    std::printf("Delaunay generator: %d small point sets satisfy the empty-circle property; n = 200000: planar, %d edges: ok\n",
                tested, p.num_edges());
}

#ifndef LT_NO_PLANARITY
static void test_planarity(int reps) {
    // Step 1: embedding of graphs given without coordinates (left-right planarity algorithm)
    Rng rng(99);
    long long planar_ok = 0, nonplanar_ok = 0;
    for (int it = 0; it < reps; ++it)
        for (int fam = 0; fam <= 10; ++fam) {
            Instance in = random_instance(fam, rng, 300);
            std::vector<std::pair<int, int>> edges = edge_list(in.g);
            for (std::size_t i = edges.size(); i > 1; --i) std::swap(edges[i - 1], edges[rng.below(i)]);
            PlanarGraph emb;
            const bool planar = planar_embedding(in.g.n, edges, emb);
            CHECK(planar);
            if (planar) {
                CHECK(check_structure(emb).empty());
                CHECK(is_planar_embedding(emb));
                std::vector<std::pair<int, int>> e2 = edge_list(emb);
                auto norm = [](std::vector<std::pair<int, int>>& v) {
                    for (auto& e : v)
                        if (e.first > e.second) std::swap(e.first, e.second);
                    std::sort(v.begin(), v.end());
                };
                norm(edges);
                norm(e2);
                CHECK(edges == e2);
                // the separator algorithm works on the computed embedding
                Options opt;
                opt.check = true;
                const std::vector<char> part = separate(emb, {}, opt);
                CHECK(verify(emb.n, edges, part, {}, 2, 3, TWO_SQRT2).ok());
                ++planar_ok;
            }
            // adding a K5 or K3,3 subdivision between random vertices of a triangulation makes it non-planar
            if (fam == 7 && in.g.n >= 8) {
                std::vector<std::pair<int, int>> bad = edge_list(in.g);       // maximal planar: any extra edge is fatal
                int u = static_cast<int>(rng.below(in.g.n)), w = static_cast<int>(rng.below(in.g.n));
                bool adjacent = u == w;
                for (auto& e : bad) adjacent = adjacent || (e.first == u && e.second == w) || (e.first == w && e.second == u);
                if (!adjacent) {
                    bad.emplace_back(u, w);
                    PlanarGraph dummy;
                    CHECK(!planar_embedding(in.g.n, bad, dummy));
                    ++nonplanar_ok;
                }
            }
        }
    // Kuratowski graphs (Fig. 2 of the paper)
    std::vector<std::pair<int, int>> k5, k33;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) k5.emplace_back(i, j);
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 6; ++j) k33.emplace_back(i, j);
    PlanarGraph dummy;
    CHECK(!planar_embedding(5, k5, dummy));
    CHECK(!planar_embedding(6, k33, dummy));
    k5.pop_back();
    k33.pop_back();
    CHECK(planar_embedding(5, k5, dummy) && is_planar_embedding(dummy));
    CHECK(planar_embedding(6, k33, dummy) && is_planar_embedding(dummy));
    std::printf("Step 1 (planar embedding): %lld planar graphs embedded and verified by Euler's formula, "
                "%lld non-planar graphs + K5 + K3,3 rejected: ok\n", planar_ok, nonplanar_ok);
}
#endif

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 400;
    test_fig5_structure();
    test_fig6_shrink();
    test_delaunay();
    test_triangulation(reps / 4 + 1);
    test_separator(reps);
    test_half(reps / 4 + 1);
    test_finite_element(reps / 4 + 1);
#ifndef LT_NO_PLANARITY
    test_planarity(reps / 4 + 1);
#endif
    if (failures) {
        std::printf("%d CHECK(S) FAILED\n", failures);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
