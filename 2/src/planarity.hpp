// Step 1 of the partitioning algorithm: "Find a planar embedding of G and
// construct a representation for it".
//
// The paper uses the Hopcroft-Tarjan planarity algorithm [10] as a black box.
// Here the linear-time left-right (LR) planarity algorithm of de Fraysseix,
// Ossona de Mendez & Rosenstiehl is implemented, in the formulation of
// U. Brandes, "The left-right planarity test" (2009): a depth-first search
// orients the edges and computes lowpoints, a second traversal checks that the
// back edges of every fork can be split consistently into a left and a right
// class, and a third one turns the left/right classes into a rotation system.
#pragma once
#include <utility>
#include <vector>

#include "planar.hpp"

namespace lt {

// Embeds the simple graph with vertices 0..n-1 and the given edges.  Returns
// false if the graph is not planar; otherwise `out` receives a planar embedding
// in which edge i of the input is stored as the half-edges 2i and 2i+1.
// Runs in O(n + m) time.
bool planar_embedding(int n, const std::vector<std::pair<int, int>>& edges, PlanarGraph& out);

}  // namespace lt
