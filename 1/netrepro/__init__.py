"""Small self-contained network-science toolkit written for the reproduction of

  * R. Albert, H. Jeong, A.-L. Barabasi, "Error and attack tolerance of complex
    networks", Nature 406, 378 (2000)
  * L. Tian, A. Bashan, D.-N. Shi, Y.-Y. Liu, "Articulation points in complex
    networks", Nat. Commun. 8, 14223 (2017)

All graph algorithms (BFS, connected components, union-find percolation,
Tarjan articulation points, greedy AP removal, AP-targeted attack, network
generators, randomisations) are implemented here from scratch; numba is only
used to compile the plain-Python loops.
"""
