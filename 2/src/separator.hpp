// Planar separator algorithm of
//   R. J. Lipton and R. E. Tarjan, "A separator theorem for planar graphs",
//   SIAM J. Appl. Math. 36 (1979) 177-189.
//
// separate()                 Theorem 4 / Corollary 2 (partitioning algorithm, Steps 2-10 of Section 3)
// separate_half()            Corollary 3 (both parts have cost at most 1/2)
// separate_finite_element()  Theorem 5 / Corollary 4 (finite element graphs)
#pragma once
#include <vector>

#include "planar.hpp"

namespace lt {

typedef long long Cost;                       // non-negative vertex costs (integers: exact comparisons)
enum : char { PART_A = 0, PART_B = 1, PART_C = 2 };

struct Options {
    int root = -1;        // root of the breadth-first search (Step 3); -1: first vertex of the component
    bool check = false;   // run internal consistency checks (slow, used by the tests)
};

struct Stats {
    int n = 0, m = 0;
    int components = 0;
    int component_size = 0;     // vertices of the most costly component
    // which part of the proof produced the partition:
    //   0  no component costs more than 2/3: separator is empty            (Theorem 4, disconnected case)
    //   1  two breadth-first levels suffice                                 (Lemma 3, light middle part)
    //   2  two levels plus a fundamental cycle of the shrunken graph        (Lemma 2 via Lemma 3)
    //   3  like 2, but a single vertex of cost > 1/3 replaces the cycle     (first line of the proof of Lemma 2)
    int case_used = 0;
    int levels = 0;             // number of non-empty BFS levels (r + 1)
    int l0 = -1, l1 = -1, l2 = -1;
    long long k = 0;            // vertices on levels 0..l1
    int level_size_l0 = 0, level_size_l2 = 0;
    int shrunk_vertices = 0;    // vertices of the shrunken graph (Step 6), including the new vertex x
    int shrunk_edges = 0;       // its edges before triangulation
    int added_edges = 0;        // edges added by the triangulation (Step 7)
    int cycle_vertices = 0;     // vertices of the final cycle that enter the separator
    long long step9_iterations = 0;   // number of improvement steps (cycles examined after the first one)
    long long step9_case2 = 0;        // ... the new edge is a chord next to a cycle tree edge (case 2 of Lemma 2)
    long long step9_case3b = 0;       // ... one tree edge leads to a vertex inside the cycle (case 3b)
    long long step9_case3c = 0;       // ... neither edge of the triangle is a tree edge (case 3c)
    long long step9_scanned = 0;      // total work of the alternating scans of Step 9
    long long step9_path = 0;         // total length of the tree paths y -> z followed in Step 9
    int size[3] = {0, 0, 0};
    Cost cost[3] = {0, 0, 0};
    Cost total_cost = 0;
    // Number of elementary loop iterations executed by Steps 2-10 (vertex visits, edge
    // scans, ...): a machine-independent measure of the running time, O(n) by the paper.
    long long operations = 0;
    // wall-clock seconds
    double t_components = 0, t_bfs = 0, t_levels = 0, t_shrink = 0, t_triangulate = 0, t_cycle = 0, t_finish = 0, t_total = 0;
};

// Theorem 4.  `cost` may be empty (every vertex has cost 1: Corollary 2).
// Returns part[v] in {PART_A, PART_B, PART_C} such that no edge joins A and B,
// cost(A), cost(B) <= 2/3 of the total cost and |C| <= 2 sqrt(2) sqrt(n).
std::vector<char> separate(const PlanarGraph& g, const std::vector<Cost>& cost, const Options& opt = Options(),
                           Stats* stats = nullptr);

struct HalfStats {
    int rounds = 0;            // applications of Corollary 2
    int size[3] = {0, 0, 0};
    Cost cost[3] = {0, 0, 0};
    double t_total = 0;
};
// Corollary 3: cost(A), cost(B) <= 1/2, |C| <= 2 sqrt(2) sqrt(n) / (1 - sqrt(2/3)).
std::vector<char> separate_half(const PlanarGraph& g, const std::vector<Cost>& cost, HalfStats* stats = nullptr);

struct FiniteElementStats {
    int n = 0;
    int elements = 0;          // faces of the skeleton that are elements
    int k = 0;                 // largest number of boundary vertices of an element
    int new_vertices = 0;      // vertices inserted into elements with >= 4 boundary vertices
    int bad_faces = 0;         // elements whose diagonals join A** and B**
    int moved = 0;             // boundary vertices of bad faces moved into the separator
    int size[3] = {0, 0, 0};
    Stats inner;               // statistics of the application of Theorem 4 to G**
};
// Theorem 5: the finite element graph consists of the skeleton plus all diagonals
// of every element.  Elements are all faces of the skeleton except the face to
// the left of `outer_half_edge` (pass -1 if every face is an element).  Every
// element must be bounded by a simple cycle.
std::vector<char> separate_finite_element(const PlanarGraph& skeleton, int outer_half_edge, const std::vector<Cost>& cost,
                                          FiniteElementStats* stats = nullptr);
// Edges of the finite element graph (skeleton edges plus element diagonals).
std::vector<std::pair<int, int>> finite_element_edges(const PlanarGraph& skeleton, int outer_half_edge);

// ---- verification helpers -------------------------------------------------
struct Verdict {
    bool is_partition = false;     // every vertex in exactly one of A, B, C
    bool separated = false;        // no edge joins A and B
    bool balanced = false;         // cost(A), cost(B) <= alpha * total
    bool small = false;            // |C| <= beta * sqrt(n)
    bool ok() const { return is_partition && separated && balanced && small; }
};
// alpha = alpha_num / alpha_den; the size bound is |C| <= bound_coeff * sqrt(n).
Verdict verify(int n, const std::vector<std::pair<int, int>>& edges, const std::vector<char>& part,
               const std::vector<Cost>& cost, long long alpha_num, long long alpha_den, double bound_coeff);

// Internal building blocks exposed for the tests.
// Step 7: make every face a triangle by adding edges (no loops are created).
void triangulate(PlanarGraph& h, long long* operations = nullptr);
// Step 6: contract the subtree formed by the vertices with in_tree[v] != 0 (tree edges
// par[v] = half-edge from v to its parent, rooted at `root`) into the single vertex 0 of
// the result H; the vertices verts[1..] (with hid[verts[i]] = i) are kept, all others are
// deleted.  The edges incident to the subtree are scanned clockwise around it; loops and
// multiple edges are dropped.  x_edge[i] = half-edge of H from vertex i to vertex 0 (or
// -1), map[h] = half-edge of H corresponding to half-edge h of G (or -1).
PlanarGraph shrink_tree(const PlanarGraph& g, int root, const std::vector<char>& in_tree, const std::vector<int>& par,
                        const std::vector<int>& hid, const std::vector<int>& verts, std::vector<int>& x_edge,
                        std::vector<int>& map, long long* operations = nullptr);
// Insert a new vertex into the face to the left of half-edge h and join it to the
// boundary vertices of that face (each distinct vertex once).  Returns its index.
int add_vertex_in_face(PlanarGraph& g, int h);

}  // namespace lt
