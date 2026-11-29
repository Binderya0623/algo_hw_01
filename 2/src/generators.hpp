// Planar test graphs (own generators).
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

#include "planar.hpp"

namespace lt {

// deterministic 64-bit generator (splitmix64), identical on every platform
struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::uint64_t below(std::uint64_t n) { return next() % n; }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// planar graph with a straight-line drawing
struct GeomGraph {
    int n = 0;
    std::vector<std::pair<int, int>> edges;
    std::vector<double> x, y;
};

GeomGraph make_grid(int rows, int cols);                 // square grid (Fig. 1 of the paper)
GeomGraph make_triangular_grid(int rows, int cols);      // grid with one diagonal per cell
GeomGraph make_polar_grid(int rings, int sectors);       // centre + concentric rings joined by spokes
GeomGraph make_hex_grid(int rows, int cols);             // honeycomb (hexagonal faces)
GeomGraph make_delaunay(int n, std::uint64_t seed);      // Delaunay triangulation of random points
// keep every edge with probability `keep`; if `connected`, a random spanning tree is always kept
GeomGraph thin_edges(const GeomGraph& g, double keep, std::uint64_t seed, bool connected);

PlanarGraph embed(const GeomGraph& g);
// half-edge whose left face is the unbounded face of the drawing
int outer_half_edge(const PlanarGraph& g, const GeomGraph& geom);

// random stacked triangulation (planar 3-tree, "Apollonian network"): repeatedly
// insert a vertex into a random triangular face.  Diameter O(log n).
PlanarGraph make_stacked_triangulation(int n, std::uint64_t seed);
// random recursive tree with a random rotation system (every rotation system of a tree is planar)
PlanarGraph make_random_tree(int n, std::uint64_t seed);
// relabel the vertices by a random permutation (keeps the embedding)
PlanarGraph shuffle_labels(const PlanarGraph& g, std::uint64_t seed, std::vector<int>* perm = nullptr);

}  // namespace lt
