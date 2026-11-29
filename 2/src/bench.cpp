// Experiments for the reproduction of Lipton & Tarjan (1979).
//
//   lt_bench scaling  <out.csv> [max_n] [roots]   separator quality + running time vs n for all graph families
//   lt_bench roots    <out.csv> [n] [roots]       distribution over the choice of the BFS root
//   lt_bench costs    <out.csv> [n] [reps]        Theorem 4 with random non-uniform vertex costs
//   lt_bench half     <out.csv> [max_n]           Corollary 3 (parts of cost <= 1/2)
//   lt_bench fe       <out.csv> [max_n]           Theorem 5 (finite element graphs)
//   lt_bench grid     <out.csv> [max_k]           Theorem 6 (lower bound on grids): exhaustive + our separators
//   lt_bench dump     <out_prefix>                small examples with coordinates for the figures
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "generators.hpp"
#include "planar.hpp"
#include "planarity.hpp"
#include "separator.hpp"

using namespace lt;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Family {
    std::string name;
    std::function<PlanarGraph(int n, std::uint64_t seed, GeomGraph* geom)> make;   // about n vertices
};

static std::vector<Family> families() {
    auto geo = [](GeomGraph g, GeomGraph* out) {
        PlanarGraph p = embed(g);
        if (out) *out = std::move(g);
        return p;
    };
    std::vector<Family> f;
    f.push_back({"grid", [=](int n, std::uint64_t, GeomGraph* o) {
                     const int k = std::max(1, static_cast<int>(std::lround(std::sqrt(static_cast<double>(n)))));
                     return geo(make_grid(k, k), o);
                 }});
    f.push_back({"grid 1:16", [=](int n, std::uint64_t, GeomGraph* o) {
                     const int r = std::max(1, static_cast<int>(std::lround(std::sqrt(n / 16.0))));
                     return geo(make_grid(r, 16 * r), o);
                 }});
    f.push_back({"triangular grid", [=](int n, std::uint64_t, GeomGraph* o) {
                     const int k = std::max(2, static_cast<int>(std::lround(std::sqrt(static_cast<double>(n)))));
                     return geo(make_triangular_grid(k, k), o);
                 }});
    f.push_back({"hexagonal grid", [=](int n, std::uint64_t, GeomGraph* o) {
                     const int k = std::max(1, static_cast<int>(std::lround(std::sqrt(n / 2.0))));
                     return geo(make_hex_grid(k, k), o);
                 }});
    f.push_back({"polar grid", [=](int n, std::uint64_t, GeomGraph* o) {
                     const int r = std::max(1, static_cast<int>(std::lround(std::sqrt(n / 6.0))));
                     return geo(make_polar_grid(r, 6 * r), o);
                 }});
    f.push_back({"Delaunay", [=](int n, std::uint64_t seed, GeomGraph* o) { return geo(make_delaunay(std::max(n, 3), seed), o); }});
    f.push_back({"Delaunay 60% edges", [=](int n, std::uint64_t seed, GeomGraph* o) {
                     return geo(thin_edges(make_delaunay(std::max(n, 3), seed), 0.6, seed + 17, true), o);
                 }});
    f.push_back({"stacked triangulation", [](int n, std::uint64_t seed, GeomGraph*) { return make_stacked_triangulation(n, seed); }});
    f.push_back({"random tree", [](int n, std::uint64_t seed, GeomGraph*) { return make_random_tree(n, seed); }});
    return f;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------------------
static int cmd_scaling(const char* out, int max_n, int roots) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "family,n,m,seed,root,case,levels,l0,l1,l2,size_l0,size_l2,cycle_vertices,shrunk_vertices,added_edges,"
                    "sizeA,sizeB,sizeC,step9_iterations,step9_case2,step9_case3b,step9_case3c,step9_scanned,step9_path,"
                    "operations,t_total,t_components,t_bfs,t_levels,t_shrink,t_triangulate,t_cycle,t_finish,t_embed_lr,valid\n");
    const double bound = 2.0 * std::sqrt(2.0);
    for (const Family& fam : families()) {
        for (int n = 1000; n <= max_n; n *= 2) {
            const std::uint64_t seed = 1000 + n;
            const double t0 = now();
            PlanarGraph g = fam.make(n, seed, nullptr);
            const std::vector<std::pair<int, int>> edges = edge_list(g);
            // Step 1 from scratch: left-right planarity algorithm on the bare edge list
            std::vector<double> te;
            for (int rep = 0; rep < 3; ++rep) {
                PlanarGraph emb;
                const double t1 = now();
                const bool ok = planar_embedding(g.n, edges, emb);
                te.push_back(now() - t1);
                if (!ok) std::fprintf(stderr, "planarity test failed on a planar graph!\n");
            }
            const double t_embed = median(te);
            Rng rng(seed * 31 + 7);
            for (int r = 0; r < roots; ++r) {
                Options opt;
                opt.root = r == 0 ? 0 : static_cast<int>(rng.below(g.n));
                Stats best;
                std::vector<double> tt;
                std::vector<char> part;
                for (int rep = 0; rep < 5; ++rep) {            // median of 5 timings
                    Stats st;
                    part = separate(g, {}, opt, &st);
                    tt.push_back(st.t_total);
                    if (rep == 0 || st.t_total < best.t_total) best = st;
                }
                const Verdict v = verify(g.n, edges, part, {}, 2, 3, bound);
                std::fprintf(f, "%s,%d,%d,%llu,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,"
                                "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n",
                             fam.name.c_str(), g.n, g.num_edges(), static_cast<unsigned long long>(seed), opt.root, best.case_used,
                             best.levels, best.l0, best.l1, best.l2, best.level_size_l0, best.level_size_l2, best.cycle_vertices,
                             best.shrunk_vertices, best.added_edges, best.size[0], best.size[1], best.size[2],
                             best.step9_iterations, best.step9_case2, best.step9_case3b, best.step9_case3c, best.step9_scanned,
                             best.step9_path, best.operations, median(tt), best.t_components, best.t_bfs, best.t_levels, best.t_shrink,
                             best.t_triangulate, best.t_cycle, best.t_finish, t_embed, v.ok() ? 1 : 0);
            }
            std::fflush(f);
            std::printf("%-22s n = %8d  m = %8d   (%.1f s)\n", fam.name.c_str(), g.n, g.num_edges(), now() - t0);
            std::fflush(stdout);
        }
    }
    std::fclose(f);
    return 0;
}

static int cmd_roots(const char* out, int n, int roots) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "family,n,root,case,sizeA,sizeB,sizeC,valid\n");
    const double bound = 2.0 * std::sqrt(2.0);
    for (const Family& fam : families()) {
        PlanarGraph g = fam.make(n, 4242, nullptr);
        const std::vector<std::pair<int, int>> edges = edge_list(g);
        Rng rng(99);
        for (int r = 0; r < roots; ++r) {
            Options opt;
            opt.root = static_cast<int>(rng.below(g.n));
            Stats st;
            const std::vector<char> part = separate(g, {}, opt, &st);
            const Verdict v = verify(g.n, edges, part, {}, 2, 3, bound);
            std::fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%d\n", fam.name.c_str(), g.n, opt.root, st.case_used, st.size[0], st.size[1],
                         st.size[2], v.ok() ? 1 : 0);
        }
        std::printf("%-22s n = %d: %d roots\n", fam.name.c_str(), g.n, roots);
        std::fflush(stdout);
    }
    std::fclose(f);
    return 0;
}

static int cmd_costs(const char* out, int n, int reps) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "family,n,cost_model,case,sizeC,costA,costB,costC,total,valid\n");
    const double bound = 2.0 * std::sqrt(2.0);
    const char* models[] = {"uniform random", "heavy tailed", "90% zero", "one vertex 40%"};
    for (const Family& fam : families()) {
        PlanarGraph g = fam.make(n, 777, nullptr);
        const std::vector<std::pair<int, int>> edges = edge_list(g);
        Rng rng(5);
        for (int model = 0; model < 4; ++model)
            for (int r = 0; r < reps; ++r) {
                std::vector<Cost> cost(g.n);
                Cost sum = 0;
                for (int v = 0; v < g.n; ++v) {
                    if (model == 0) cost[v] = 1 + rng.below(100);
                    if (model == 1) cost[v] = static_cast<Cost>(1.0 / std::pow(1.0 - rng.uniform() * 0.999999, 1.2));   // Pareto
                    if (model == 2) cost[v] = rng.below(10) == 0 ? 1 + rng.below(100) : 0;
                    if (model == 3) cost[v] = 1 + rng.below(10);
                    sum += cost[v];
                }
                if (model == 3) cost[rng.below(g.n)] += 2 * sum / 3;       // 40% of the new total
                Options opt;
                opt.root = static_cast<int>(rng.below(g.n));
                Stats st;
                const std::vector<char> part = separate(g, cost, opt, &st);
                const Verdict v = verify(g.n, edges, part, cost, 2, 3, bound);
                std::fprintf(f, "%s,%d,%s,%d,%d,%lld,%lld,%lld,%lld,%d\n", fam.name.c_str(), g.n, models[model], st.case_used,
                             st.size[2], st.cost[0], st.cost[1], st.cost[2], st.total_cost, v.ok() ? 1 : 0);
            }
        std::printf("%-22s n = %d: 4 cost models x %d runs\n", fam.name.c_str(), g.n, reps);
        std::fflush(stdout);
    }
    std::fclose(f);
    return 0;
}

static int cmd_half(const char* out, int max_n) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "family,n,rounds,sizeA,sizeB,sizeC,t_total,valid\n");
    const double coeff = 2.0 * std::sqrt(2.0) / (1.0 - std::sqrt(2.0 / 3.0));
    for (const Family& fam : families())
        for (int n = 1000; n <= max_n; n *= 4) {
            PlanarGraph g = fam.make(n, 31337 + n, nullptr);
            HalfStats hs;
            const std::vector<char> part = separate_half(g, {}, &hs);
            const Verdict v = verify(g.n, edge_list(g), part, {}, 1, 2, coeff);
            std::fprintf(f, "%s,%d,%d,%d,%d,%d,%.6g,%d\n", fam.name.c_str(), g.n, hs.rounds, hs.size[0], hs.size[1], hs.size[2],
                         hs.t_total, v.ok() ? 1 : 0);
            std::fflush(f);
        }
    std::fclose(f);
    return 0;
}

static int cmd_fe(const char* out, int max_n) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "skeleton,n,elements,k,fe_edges,new_vertices,bad_faces,moved,sizeA,sizeB,sizeC,bound,valid\n");
    struct Sk {
        const char* name;
        std::function<GeomGraph(int)> make;
    };
    const std::vector<Sk> sks = {
        {"square elements (k = 4)", [](int n) { int k = static_cast<int>(std::lround(std::sqrt(static_cast<double>(n)))); return make_grid(k, k); }},
        {"hexagonal elements (k = 6)", [](int n) { int k = static_cast<int>(std::lround(std::sqrt(n / 2.0))); return make_hex_grid(k, k); }},
        {"polar mesh (k = 4)", [](int n) { int r = std::max(1, static_cast<int>(std::lround(std::sqrt(n / 6.0)))); return make_polar_grid(r, 6 * r); }},
        {"Delaunay 60% edges (mixed)", [](int n) { return thin_edges(make_delaunay(n, 5 + n), 0.6, 9, true); }},
    };
    for (const Sk& sk : sks)
        for (int n = 1000; n <= max_n; n *= 4) {
            GeomGraph geom = sk.make(n);
            // elements must be bounded by simple cycles: skip skeletons with cut vertices on a face
            PlanarGraph skel = embed(geom);
            const int outer = outer_half_edge(skel, geom);
            FiniteElementStats fs;
            const std::vector<char> part = separate_finite_element(skel, outer, {}, &fs);
            const std::vector<std::pair<int, int>> fe = finite_element_edges(skel, outer);
            const double coeff = 4.0 * (fs.k / 2);
            const Verdict v = verify(skel.n, fe, part, {}, 2, 3, coeff);
            std::fprintf(f, "%s,%d,%d,%d,%zu,%d,%d,%d,%d,%d,%d,%.6g,%d\n", sk.name, skel.n, fs.elements, fs.k, fe.size(),
                         fs.new_vertices, fs.bad_faces, fs.moved, fs.size[0], fs.size[1], fs.size[2],
                         coeff * std::sqrt(static_cast<double>(skel.n)), v.ok() ? 1 : 0);
            std::fflush(f);
        }
    std::fclose(f);
    return 0;
}

// Theorem 6: for a k x k grid and any vertex set A with alpha n <= |A| <= n/2 the number of
// vertices outside A adjacent to A is at least k min(1/2, sqrt(alpha)).
static int cmd_grid(const char* out, int max_k) {
    std::FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "kind,k,n,sizeA,boundary,bound\n");
    // (a) exhaustive search over all subsets A of the k x k grid (k <= 5: 2^25 subsets)
    for (int k = 2; k <= std::min(max_k, 5); ++k) {
        const int n = k * k;
        std::vector<int> best(n + 1, n + 1);
        std::uint32_t col0 = 0, colk = 0;
        for (int r = 0; r < k; ++r) {
            col0 |= 1u << (r * k);
            colk |= 1u << (r * k + k - 1);
        }
        const std::uint32_t full = n == 32 ? 0xffffffffu : ((1u << n) - 1);
        for (std::uint32_t a = 1; a <= full && a != 0; ++a) {
            const std::uint32_t nb = ((a << k) | (a >> k) | ((a & ~colk) << 1) | ((a & ~col0) >> 1)) & full & ~a;
            const int sz = __builtin_popcount(a), b = __builtin_popcount(nb);
            if (b < best[sz]) best[sz] = b;
            if (a == full) break;
        }
        for (int sz = 1; 2 * sz <= n; ++sz)
            std::fprintf(f, "exhaustive,%d,%d,%d,%d,%.6f\n", k, n, sz, best[sz],
                         k * std::min(0.5, std::sqrt(static_cast<double>(sz) / n)));
        std::printf("exhaustive lower-bound check, k = %d done\n", k);
        std::fflush(stdout);
    }
    // (b) the separators produced by the algorithm on k x k grids, many roots
    Rng rng(6);
    for (int k = 4; k <= max_k * 40; k = k < 16 ? k + 1 : k * 2) {
        PlanarGraph g = embed(make_grid(k, k));
        for (int r = 0; r < 20; ++r) {
            Options opt;
            opt.root = static_cast<int>(rng.below(g.n));
            Stats st;
            const std::vector<char> part = separate(g, {}, opt, &st);
            // A := the smaller of the two parts; its outside neighbours all lie in C
            const char small = st.size[0] <= st.size[1] ? PART_A : PART_B;
            std::vector<char> adj(g.n, 0);
            for (int h = 0; h < g.num_half_edges(); ++h)
                if (part[g.org[h]] == small && part[g.dst(h)] != small) adj[g.dst(h)] = 1;
            int boundary = 0;
            for (char c : adj) boundary += c;
            const int sa = st.size[static_cast<int>(small)];
            std::fprintf(f, "algorithm,%d,%d,%d,%d,%.6f\n", k, g.n, sa, boundary,
                         k * std::min(0.5, std::sqrt(static_cast<double>(sa) / g.n)));
        }
    }
    std::fclose(f);
    return 0;
}

// write a graph with coordinates, BFS levels and the computed partition
static void dump_one(const std::string& path, const GeomGraph& geom, int root, bool half) {
    PlanarGraph g = embed(geom);
    Options opt;
    opt.root = root;
    Stats st;
    std::vector<char> part = half ? separate_half(g, {}) : separate(g, {}, opt, &st);
    std::vector<int> level(g.n, -1), q;
    level[root] = 0;
    q.push_back(root);
    for (std::size_t i = 0; i < q.size(); ++i) {
        const int v = q[i];
        int h = g.first[v];
        if (h < 0) continue;
        do {
            if (level[g.dst(h)] < 0) {
                level[g.dst(h)] = level[v] + 1;
                q.push_back(g.dst(h));
            }
            h = g.cw[h];
        } while (h != g.first[v]);
    }
    std::FILE* f = std::fopen(path.c_str(), "w");
    std::fprintf(f, "# n m root case l0 l1 l2 sizeA sizeB sizeC\n%d %d %d %d %d %d %d %d %d %d\n", g.n, g.num_edges(), root,
                 st.case_used, st.l0, st.l1, st.l2, st.size[0], st.size[1], st.size[2]);
    for (int v = 0; v < g.n; ++v) std::fprintf(f, "%.6f %.6f %d %d\n", geom.x[v], geom.y[v], static_cast<int>(part[v]), level[v]);
    for (const auto& e : geom.edges) std::fprintf(f, "%d %d\n", e.first, e.second);
    std::fclose(f);
}

static int cmd_dump(const std::string& prefix) {
    dump_one(prefix + "grid_corner.txt", make_grid(40, 40), 0, false);
    dump_one(prefix + "grid_centre.txt", make_grid(40, 40), 20 * 40 + 20, false);
    dump_one(prefix + "grid_long.txt", make_grid(12, 120), 0, false);
    dump_one(prefix + "polar.txt", make_polar_grid(14, 84), 0, false);
    GeomGraph d = make_delaunay(2500, 12);
    dump_one(prefix + "delaunay.txt", d, 0, false);
    // a root in the middle of the point set
    int mid = 0;
    double best = 1e300;
    for (int v = 0; v < d.n; ++v) {
        const double dx = d.x[v] - (1 << 21), dy = d.y[v] - (1 << 21);
        if (dx * dx + dy * dy < best) {
            best = dx * dx + dy * dy;
            mid = v;
        }
    }
    dump_one(prefix + "delaunay_centre.txt", d, mid, false);
    dump_one(prefix + "delaunay_thin.txt", thin_edges(d, 0.6, 3, true), mid, false);
    dump_one(prefix + "delaunay_half.txt", d, mid, true);
    dump_one(prefix + "hex.txt", make_hex_grid(28, 28), 0, false);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: lt_bench scaling|roots|costs|half|fe|grid|dump <output> [args]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    auto arg = [&](int i, int def) { return argc > i ? std::atoi(argv[i]) : def; };
    if (cmd == "scaling") return cmd_scaling(argv[2], arg(3, 1 << 20), arg(4, 5));
    if (cmd == "roots") return cmd_roots(argv[2], arg(3, 100000), arg(4, 200));
    if (cmd == "costs") return cmd_costs(argv[2], arg(3, 50000), arg(4, 25));
    if (cmd == "half") return cmd_half(argv[2], arg(3, 1 << 20));
    if (cmd == "fe") return cmd_fe(argv[2], arg(3, 1 << 20));
    if (cmd == "grid") return cmd_grid(argv[2], arg(3, 5));
    if (cmd == "dump") return cmd_dump(argv[2]);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}
