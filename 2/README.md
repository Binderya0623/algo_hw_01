# Task 2 — "A separator theorem for planar graphs" (Lipton & Tarjan, 1979)

Paper: `Lipton1979.pdf` (SIAM J. Appl. Math. 36, 177–189). It proves that the vertices of any
n-vertex planar graph can be split into sets A, B, C with no edge between A and B,
|A|, |B| ≤ 2n/3 and |C| ≤ 2√2·√n, and gives a linear-time algorithm that finds such a partition.

This directory contains my own C++17 implementation of the whole paper and the experiments that
check each of its statements.

| statement of the paper | where | checked by |
|---|---|---|
| Section 3, representation of an embedded planar graph (Fig. 5) | `src/planar.hpp/.cpp` | Fig. 5 example in the tests |
| Step 1: planar embedding | `src/planarity.cpp` (left-right planarity algorithm) | Euler's formula on every embedding |
| Steps 2–10: partitioning algorithm; Theorem 4 (vertex costs), Corollary 2 | `src/separator.cpp`, `separate()` | `lt_bench scaling / roots / costs` |
| Step 6: shrinking a subtree (Fig. 6) | `shrink_tree()` | the example of Fig. 6 is a unit test |
| Step 7: triangulation | `triangulate()` | all faces triangles, 3n − 6 edges, planar |
| Lemma 2 (cycle of the spanning tree), Steps 8–9 | `CycleFinder` in `src/separator.cpp` | internal consistency checks, see below |
| Corollary 3 (both parts ≤ 1/2) | `separate_half()` | `lt_bench half` |
| Theorem 5, Corollary 4 (finite element graphs) | `separate_finite_element()` | `lt_bench fe` |
| Theorem 6 (lower bound for grids) | `lt_bench grid` | exhaustive search + the algorithm's separators |
| "O(n) time" | — | `lt_bench scaling`: operation counts and wall-clock time |

Section 4 of the paper only announces applications ("we shall present the details in a
subsequent paper"); they are not implemented.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
./build/test_separator 400            # all tests (≈ 3 s)
./run_all.sh                          # tests + every experiment + figures (≈ 15 min, see the script)
./build/lt_separator edges.txt        # separator of any planar graph given as an edge list
```

`run_all.sh` needs matplotlib (`../.venv`, see `../1/requirements.txt`) for the figures only.
The code also builds unchanged with MinGW g++ on Windows.

## How the algorithm is implemented

* **Data structure.** Exactly the one of the paper: every edge stores its two endpoints and, for
  each endpoint, the edges that follow it clockwise and counter-clockwise; every vertex stores
  one incident edge. (Edge e is the pair of half-edges 2e, 2e+1.)
* **Step 1.** The paper cites the Hopcroft–Tarjan planarity algorithm as a black box. I
  implemented the simpler linear-time left-right planarity algorithm (de Fraysseix–Rosenstiehl,
  in Brandes' formulation), fully iterative, which either returns a rotation system or reports
  that the graph is not planar. Graphs that come with a straight-line drawing can instead be
  embedded by sorting the edges around each vertex by angle.
* **Steps 2–5** follow the paper literally: components, breadth-first levels L(l), the level l₁
  where the cost reaches 1/2, the highest l₀ ≤ l₁ with L(l₀) + 2(l₁ − l₀) ≤ 2√k and the lowest
  l₂ > l₁ with L(l₂) + 2(l₂ − l₁ − 1) ≤ 2√(n − k). The comparisons are done on integers.
* **Step 6.** The tree on levels 0…l₀ is walked clockwise (an Euler tour through the rotation
  system); the first edge met for each vertex of level l₀ + 1 becomes its edge to the new
  vertex x, loops and multiple edges are dropped. On the graph of Fig. 6(a) the result is the
  graph of Fig. 6(c): x is joined to 4, 6, 5 in this clockwise order.
* **Step 7.** Every face is triangulated by cutting off corners whose two neighbours are
  distinct vertices, so no loop is ever created (parallel edges can appear and are harmless).
* **Steps 8–9.** The cycle of a non-tree edge is kept as marks on its vertices. The cost on one
  side of a cycle is the sum, over the tree edges leaving the cycle on that side, of descendant
  costs — the rule of Step 8. In the case where neither edge of the inner triangle is a tree
  edge, the two candidate cycles are scanned alternately, one unit of work each, and the scan
  stops as soon as one side is exhausted, as required by the paper's O(n) proof. Ancestor tests
  use preorder intervals of the spanning tree, O(1) each.
* **Step 10** and the disconnected case follow the proofs of Lemma 3 and Theorem 4, including
  the shortcut for a single vertex of cost > 1/3.
* **Corollary 3** repeats Corollary 2 on the larger part, as in the proof. **Theorem 5** inserts
  one vertex into every element with ≥ 4 boundary vertices, separates that planar graph and
  moves the smaller side of every "bad face" into the separator.

Vertex costs are 64-bit integers, so every inequality of the paper is tested exactly.

## Correctness

`tests/test_separator.cpp` (also run under AddressSanitizer/UBSan):

* 220,000 random planar graphs (grids, triangular, hexagonal and polar grids, Delaunay
  triangulations, Delaunay with deleted edges — connected and disconnected —, stacked
  triangulations, trees; ≤ 400 vertices; random vertex labels, random roots; unit, random, mostly
  zero and very unbalanced costs). Every partition is verified: A, B, C partition V, no A–B edge,
  cost(A), cost(B) ≤ 2/3, |C| ≤ 2√2·√n. With `Options::check` the implementation also
  re-derives its own bookkeeping after Step 9: the triangulation is planar with 3n − 6 edges, the
  cycle marks equal the fundamental cycle, the incrementally maintained inside cost equals a
  fresh recomputation, both sides cost ≤ 2/3, and no edge of the triangulation crosses the cycle.
* All four branches of the proof occur (components only 15,868 times, two levels 139,081, levels
  plus cycle 41,971, heavy vertex 23,080) and all three cases of Lemma 2 in Step 9 (case 2:
  305,489 improvement steps, case 3b: 509,313, case 3c: 228,436).
* 11,011 graphs for Corollary 3, 4,004 finite element graphs for Theorem 5 (checked against all
  skeleton edges *and* all element diagonals), 11,011 embeddings from the planarity algorithm
  (Euler's formula, same edge set, separator recomputed on them), K₅, K₃,₃ and 913 other
  non-planar graphs rejected.

## Results versus the paper

Experiments: nine graph families, n = 10³ … 4.1 × 10⁶ (13 sizes), 5 BFS roots each — 585 runs;
300 random roots on each family at n ≈ 10⁵ — 2,700 runs; 900 runs with non-uniform costs.

| statement | result |
|---|---|
| Theorem 4 / Corollary 2: \|C\| ≤ 2√2·√n ≈ 2.828 √n | holds in every run. Largest \|C\|/√n: 2.81 in the scaling runs, 2.824 over the random roots; in the tests the bound is attained with equality (n = 72, \|C\| = 24) |
| \|A\|, \|B\| ≤ 2n/3 | holds in every run; the larger part reaches 0.6667 n |
| Theorem 4 with arbitrary non-negative costs | 900 runs (uniform, heavy-tailed, 90% zeros, one vertex holding 40%): max(cost A, cost B)/total ≤ 0.66667, \|C\| ≤ 2.81 √n |
| Lemma 3: two levels suffice when the middle part is light | used in 1,019 of 2,700 random-root runs (all 300 roots of the elongated grid, 251 of the square grid, 287 of the hexagonal and 181 of the triangular grid) |
| Lemma 2: otherwise a fundamental cycle of the shrunken, triangulated graph | used in the other 1,681 runs; Step 9 needed 27.3 million improvement steps in the scaling runs (49.6% case 2, 49.9% case 3b, 0.5% case 3c) |
| Step 9 is O(n) overall | scanned edges + path steps ≤ 3.3 per vertex, improvement steps ≤ 0.66 per vertex (worst: random trees), independent of n |
| the algorithm runs in O(n) time | elementary steps of Steps 2–10 per vertex + edge: between 6.0 and 25.5 for every family, size and root, with no trend in n (e.g. Delaunay 17.33 at n = 10³ and 17.07 at n = 4 × 10⁶; two-level case 6.0–7.3, cycle case 15–25.5). Wall-clock time: see below |
| Corollary 3: parts ≤ 1/2, \|C\| ≤ 2√2·√n/(1 − √(2/3)) ≈ 15.41 √n | 54 runs up to n = 10⁶: larger part ≤ 0.4998 n, \|C\| ≤ 10.46 √n, at most 33 rounds |
| Theorem 5 / Corollary 4: finite element graphs, \|C\| ≤ 4⌊k/2⌋√n | 24 graphs up to n = 10⁶ (square elements k = 4, hexagonal k = 6, polar meshes, irregular elements up to k = 25): valid on all element diagonals, \|C\| ≤ 0.25 of the bound; 744 bad faces had to be repaired |
| Theorem 6: in a k × k grid a set A with αn ≤ \|A\| ≤ n/2 has ≥ k·min(1/2, √α) outside neighbours | exhaustive check of all subsets for k = 2, 3, 4, 5 (33.5 million subsets for k = 5): true for every size of A, the optimum exceeds the bound by at least one vertex. For the 320 separators the algorithm finds on grids from 4 × 4 to 128 × 128 the boundary of the smaller part is 1.6–5.1 times the bound (median 2.0) |
| Step 1 in O(n) | embedding from the bare edge list: 0.1–0.4 µs per vertex up to 6 × 10⁴ vertices and 0.2–1.8 µs at 4 × 10⁶ (cache effects, see below); every result is a valid planar embedding of the input |

### Running time

Median of 5 runs, one thread, unit costs, BFS root varied. Laptop: Core i5-1235U, g++ 13 -O2.

| family | time per vertex, Steps 2–10 (ns) at n = 10³ / 6.4 × 10⁴ / 10⁶ / 4 × 10⁶ | total at n = 4 × 10⁶ (s) | Step 1 (ns per vertex) at the same n |
|---|---|---|---|
| grid | 16 / 17 / 40 / 71 | 0.29 | 112 / 167 / 198 / 210 |
| grid 1:16 | 18 / 20 / 38 / 51 | 0.21 | 129 / 137 / 193 / 208 |
| triangular grid | 20 / 68 / 48 / 84 | 0.35 | 154 / 188 / 288 / 311 |
| hexagonal grid | 17 / 18 / 34 / 49 | 0.20 | 106 / 118 / 161 / 171 |
| polar grid | 64 / 70 / 130 / 134 | 0.55 | 120 / 137 / 199 / 210 |
| Delaunay triangulation | 137 / 200 / 434 / 599 | 2.45 | 229 / 310 / 508 / 649 |
| Delaunay, 40% of the edges removed | 138 / 197 / 388 / 535 | 2.19 | 186 / 256 / 428 / 549 |
| stacked triangulation | 113 / 249 / 1012 / 1248 | 5.11 | 198 / 439 / 1504 / 1830 |
| random tree | 71 / 152 / 416 / 568 | 2.33 | 96 / 139 / 665 / 833 |

The number of elementary steps per vertex is constant, yet the time per vertex grows by a factor
3–10 between 10³ and 4 × 10⁶ vertices (a power-law fit of time against n gives exponents
1.17–1.40). The growth sets in where the arrays stop fitting into the caches and is largest
for the stacked triangulations, whose neighbours are scattered over the whole index range, so
it is a memory-hierarchy effect of the machine, not of the algorithm. Where the two-level case
applies (grids from a corner) the whole algorithm costs 15–20 ns per vertex at small n, almost
all of it in Steps 2 and 3. The cycle case costs 5–10 times more: at n = 4 × 10⁶, 36–51% of the
time is Step 6 (building the shrunken graph), 2–23% the triangulation and 3–24% Steps 8–9
(`figures/fig_steps.png`).

The same benchmark on a desktop (Core i7-14700KF, 33 MB L3 cache, MinGW g++ 13 -O2, Windows),
all 585 partitions valid there as well:

| family | time per vertex, Steps 2–10 (ns) at n = 10³ / 6.4 × 10⁴ / 10⁶ / 4 × 10⁶ | total at n = 4 × 10⁶ (s) | Step 1 (ns per vertex) at the same n |
|---|---|---|---|
| grid | 13 / 19 / 36 / 51 | 0.21 | 166 / 162 / 146 / 146 |
| grid 1:16 | 13 / 19 / 32 / 48 | 0.19 | 138 / 152 / 147 / 154 |
| triangular grid | 15 / 72 / 39 / 60 | 0.25 | 182 / 197 / 200 / 209 |
| hexagonal grid | 12 / 12 / 30 / 39 | 0.16 | 68 / 112 / 116 / 121 |
| polar grid | 48 / 59 / 80 / 84 | 0.34 | 106 / 133 / 150 / 143 |
| Delaunay triangulation | 105 / 135 / 265 / 352 | 1.44 | 171 / 241 / 340 / 393 |
| Delaunay, 40% of the edges removed | 104 / 133 / 231 / 319 | 1.31 | 148 / 192 / 271 / 327 |
| stacked triangulation | 98 / 194 / 604 / 895 | 3.67 | 148 / 335 / 927 / 1330 |
| random tree | 64 / 108 / 224 / 373 | 1.53 | 54 / 96 / 346 / 579 |

With the larger cache the growth is smaller (fitted exponents 1.13–1.38 for Steps 2–10 and
0.95–1.08 for Step 1 on the grid families, where the embedding algorithm stays cache-friendly),
which supports the cache explanation. (The 6.4 × 10⁴ value of the triangular grid is high on
both machines because several of its five roots fall into the cycle case at that size.)

### Observations beyond the paper

* The separators the algorithm returns are usually close to its own worst-case bound: on the
  316 × 316 grid and on Delaunay triangulations with random roots the mean |C|/√n is 2.2–2.7 and
  the maximum 2.82, although a grid has a separator of √n vertices. The reason is Step 5: it
  takes the *first* levels that satisfy the two inequalities, and those are designed to sum to
  2√k + 2√(n − k). The constant 2√2 is attained exactly on a 72-vertex test graph (|C| = 24).
* The cycle case often gives a partition that is only as balanced as required: over the random
  roots the larger part exceeds 0.66 n in 48% of those runs (median 0.658 n), because Step 9
  stops at the first cycle whose inside costs ≤ 2/3. The two-level case splits almost evenly
  (median 0.499 n).
* The lower bound of Theorem 6 is loose by a factor of about two for small grids (exhaustive
  optimum for k = 5: 5 boundary vertices for every |A| between 7 and 12, bound 2.5).

## Figures

| file | content |
|---|---|
| `figures/fig_examples.png` | separators drawn on grids, a polar grid, a hexagonal lattice and Delaunay triangulations |
| `figures/fig_separator_quality.png` | \|C\|/√n and max(\|A\|, \|B\|)/n versus n, with the bounds of the theorem |
| `figures/fig_runtime.png`, `fig_runtime_desktop.png` | running time of Steps 2–10 and of Step 1 versus n |
| `figures/fig_steps.png` | time per step; amortised work of Step 9; elementary steps per vertex + edge |
| `figures/fig_roots_costs.png` | distribution over 300 random BFS roots; non-uniform costs |
| `figures/fig_corollaries.png` | Corollary 3, Theorem 5, Theorem 6 |

![examples](figures/fig_examples.png)
![quality](figures/fig_separator_quality.png)
![steps](figures/fig_steps.png)
![corollaries](figures/fig_corollaries.png)

Raw data: `results/*.csv`, summary numbers: `results/summary.json`.

## Limitations

* Step 1 uses the left-right planarity algorithm instead of the Hopcroft–Tarjan algorithm cited
  by the paper (both are linear; the paper does not describe it).
* For Theorem 5 every element must be bounded by a simple cycle, and the outer face of the
  skeleton is not treated as an element.
* Timings are single-thread wall-clock times on two consumer machines; the laptop was running a
  desktop session, so individual points scatter by 10–20%.
