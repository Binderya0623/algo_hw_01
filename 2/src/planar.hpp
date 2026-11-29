// Embedded planar graph in the representation of Lipton & Tarjan, Section 3:
//
//   "a list structure whose elements correspond to the edges of the graph.
//    Stored with each edge are its endpoints and four pointers, designating the
//    edges immediately clockwise and counter-clockwise around each of the
//    endpoints of the edge.  Stored with each vertex is some incident edge."
//
// Edge e is stored as the two half-edges 2e and 2e+1 (one per endpoint), so the
// record of an edge consists of   org[2e], org[2e+1]            (endpoints)
//                                 cw[2e],  cw[2e+1]             (clockwise pointers)
//                                 ccw[2e], ccw[2e+1]            (counter-clockwise pointers)
// and first[v] is some half-edge leaving v.  twin(h) = h ^ 1.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lt {

struct PlanarGraph {
    int n = 0;
    std::vector<int> org;    // origin vertex of every half-edge
    std::vector<int> cw;     // next half-edge clockwise around org[h]
    std::vector<int> ccw;    // next half-edge counter-clockwise around org[h]
    std::vector<int> first;  // some half-edge with origin v, -1 for an isolated vertex

    PlanarGraph() = default;
    explicit PlanarGraph(int n_) : n(n_), first(n_, -1) {}

    int num_edges() const { return static_cast<int>(org.size() / 2); }
    int num_half_edges() const { return static_cast<int>(org.size()); }
    int dst(int h) const { return org[h ^ 1]; }
    // next half-edge on the boundary of the face to the left of h
    int face_next(int h) const { return cw[h ^ 1]; }

    void reserve_edges(std::size_t m) {
        org.reserve(2 * m);
        cw.reserve(2 * m);
        ccw.reserve(2 * m);
    }
    int add_vertex() {
        first.push_back(-1);
        return n++;
    }
    // Insert a new edge u-v.  Its half-edge at u is placed immediately clockwise
    // after `after_u` in the rotation of u (after_u == -1 only if u is isolated);
    // the same for v.  Returns the half-edge u -> v (its twin is v -> u).
    int add_edge(int u, int after_u, int v, int after_v) {
        int h = static_cast<int>(org.size());
        org.push_back(u);
        org.push_back(v);
        cw.push_back(h);
        cw.push_back(h + 1);
        ccw.push_back(h);
        ccw.push_back(h + 1);
        link_after(h, after_u);
        link_after(h + 1, after_v);
        return h;
    }
    int degree(int v) const {
        int h = first[v], d = 0;
        if (h < 0) return 0;
        do {
            ++d;
            h = cw[h];
        } while (h != first[v]);
        return d;
    }

  private:
    void link_after(int h, int after) {
        int v = org[h];
        if (after < 0) {
            first[v] = h;
            return;
        }
        int nxt = cw[after];
        cw[after] = h;
        ccw[h] = after;
        cw[h] = nxt;
        ccw[nxt] = h;
    }
};

// Build the embedding of a straight-line planar drawing: the rotation of every
// vertex is the clockwise angular order of its incident edges.
PlanarGraph embed_from_coordinates(int n, const std::vector<std::pair<int, int>>& edges,
                                   const std::vector<double>& x, const std::vector<double>& y);

// Build an embedding from explicit rotations: rot[v] lists the neighbours of v in
// clockwise order (simple graph).
PlanarGraph embed_from_rotations(const std::vector<std::vector<int>>& rot);

// Number of faces of the rotation system / number of connected components.
int count_faces(const PlanarGraph& g);
int count_components(const PlanarGraph& g);
// True iff the rotation system is a planar embedding (Euler: V - E + F = 1 + C,
// where isolated vertices contribute no face of their own).
bool is_planar_embedding(const PlanarGraph& g);
// Structural sanity check of the pointer structure; returns "" if consistent.
std::string check_structure(const PlanarGraph& g);
// Edge list (u, v) of the graph, one entry per edge.
std::vector<std::pair<int, int>> edge_list(const PlanarGraph& g);
// Embedded subgraph induced by the vertices with keep[v] != 0.  new_id[v] receives
// the new index of every kept vertex (-1 otherwise).
PlanarGraph induced_subgraph(const PlanarGraph& g, const std::vector<char>& keep, std::vector<int>& new_id);

}  // namespace lt
