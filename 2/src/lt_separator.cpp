// Command line tool: planar separator of a graph given as an edge list.
//
//   lt_separator <edges.txt> [root]
//
// The input has one edge "u v" per line (0-based or arbitrary non-negative
// integer labels; lines starting with '#' are ignored).  The program
//   1. finds a planar embedding (left-right planarity algorithm),
//   2. runs the Lipton-Tarjan partitioning algorithm,
// and prints one line "label part" per vertex, part in {A, B, C}.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "planar.hpp"
#include "planarity.hpp"
#include "separator.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <edge list file> [root label]\n", argv[0]);
        return 2;
    }
    std::FILE* f = std::fopen(argv[1], "r");
    if (!f) {
        std::perror(argv[1]);
        return 2;
    }
    std::map<long long, int> id;
    std::vector<long long> label;
    std::vector<std::pair<int, int>> edges;
    char line[256];
    auto get = [&](long long x) {
        auto it = id.find(x);
        if (it != id.end()) return it->second;
        id.emplace(x, static_cast<int>(label.size()));
        label.push_back(x);
        return static_cast<int>(label.size()) - 1;
    };
    while (std::fgets(line, sizeof line, f)) {
        long long a, b;
        if (line[0] == '#' || std::sscanf(line, "%lld %lld", &a, &b) != 2 || a == b) continue;
        int u = get(a), v = get(b);
        if (u > v) std::swap(u, v);
        edges.emplace_back(u, v);
    }
    std::fclose(f);
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    const int n = static_cast<int>(label.size());
    lt::PlanarGraph g;
    if (!lt::planar_embedding(n, edges, g)) {
        std::fprintf(stderr, "the graph is not planar\n");
        return 1;
    }
    lt::Options opt;
    if (argc > 2 && id.count(std::atoll(argv[2]))) opt.root = id[std::atoll(argv[2])];
    lt::Stats st;
    const std::vector<char> part = lt::separate(g, {}, opt, &st);
    std::fprintf(stderr, "n = %d, m = %zu: |A| = %d, |B| = %d, |C| = %d  (2 sqrt(2) sqrt(n) = %.1f, 2n/3 = %.1f), %.3f ms\n", n,
                 edges.size(), st.size[0], st.size[1], st.size[2], 2 * std::sqrt(2.0) * std::sqrt(static_cast<double>(n)),
                 2.0 * n / 3, 1e3 * st.t_total);
    for (int v = 0; v < n; ++v) std::printf("%lld %c\n", label[v], "ABC"[static_cast<int>(part[v])]);
    return 0;
}
