# Task 1 — robustness of complex networks: reproduction of two papers

| paper (file in this directory) | what is reproduced |
|---|---|
| R. Albert, H. Jeong, A.-L. Barabási, *Error and attack tolerance of complex networks*, Nature **406**, 378 (2000) — `albert2000.pdf` | Figs 1–4: diameter and fragmentation of exponential and scale-free networks, the Internet and the WWW under random failures and attacks |
| L. Tian, A. Bashan, D.-N. Shi, Y.-Y. Liu, *Articulation points in complex networks*, Nat. Commun. **8**, 14223 (2017) — `ArticulationPoint.pdf` | Figs 1–5: articulation points (APs), greedy AP removal (GAPR), AP-targeted attack, the analytical framework, both percolation transitions and the phase diagram |

Everything is implemented from scratch in Python (`netrepro/`): no network library is used.
The loops are plain Python compiled with numba; numpy/scipy/matplotlib are used for arrays, one
cross-check and plotting.

```
netrepro/kernels.py      BFS components, all-pairs distances, union-find removal curves,
                         Tarjan articulation points, GAPR, AP-targeted attack
netrepro/generators.py   Erdős–Rényi G(N,L), Barabási–Albert, static-model scale-free networks,
                         degree-preserving randomisation
netrepro/theory.py       analytical GAPR framework of Tian et al. (generating functions, E_n(x), dynamics)
netrepro/datasets.py     catalogue of the 59 real networks;  graphio.py, layout.py, stats.py: helpers
scripts/                 one script per experiment (see "How to run")
tests/                   cross-checks against brute-force reference implementations
results/                 raw numbers (npz / csv / json);   figures/   all plots
```

## How to run

```bash
python3 -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
PY=../.venv/bin/python
$PY tests/test_kernels.py && $PY tests/test_theory.py      # correctness checks (≈ 1 min)
$PY scripts/fetch_data.py                                  # public data sets (≈ 140 MB, into data/raw/)

$PY scripts/albert_models.py --n 10000 --reps 20           # Albert Figs 1, 2a, 3a, 3b, 4
$PY scripts/albert_real.py && $PY scripts/albert_real.py --only-ktot   # Internet + WWW
$PY scripts/albert_plot.py

$PY scripts/tian_fig1_terrorist.py                         # Tian Fig. 1
$PY scripts/tian_theory.py                                 # theory for Figs 3, 4, 5 (≈ 4 min)
$PY scripts/tian_sim_models.py --n 1000000 --reps 16       # simulations for Figs 3b, 5a (hours of CPU)
$PY scripts/tian_sim_models.py --n 100000 --reps 128
$PY scripts/tian_sim_critical.py --n 100000 --samples 6000 # inset of Fig. 5a
$PY scripts/tian_real_networks.py --reps 100               # Fig. 2
$PY scripts/tian_apta.py                                   # AP-targeted attack
$PY scripts/tian_plot.py
$PY scripts/benchmark_kernels.py                           # performance measurements
```

The light scripts were run on a laptop (i5-1235U); the Monte-Carlo scripts on a 20-core desktop
(i7-14700KF, Windows, same code, same seeds → identical numbers on both machines). The GPU of
that machine is not used: the heavy part is depth-first search (Tarjan), which is inherently
sequential, so the work was parallelised over CPU processes (one network realisation each).

---------------------------------------------------------------------------------------------

# Part A — Albert, Jeong & Barabási (2000)

## What was implemented

* **Networks.** Exponential network: Erdős–Rényi with N = 10,000 nodes and exactly 20,000 links.
  Scale-free network: Barabási–Albert growth with preferential attachment, m = 2 (19,997 links,
  ⟨k⟩ = 4.00). Internet: the NLANR inter-domain map of 15 Nov 1999 — **6,209 nodes** (the paper:
  6,209), 12,206 links (paper: 12,200). WWW: the nd.edu sample of the authors — **325,729
  documents**, 1,497,134 links of which 1,469,679 are distinct and not self-links (paper: 325,729
  nodes, 1,469,680 links in the text).
* **Removal.** *Failure* = nodes removed in random order; *attack* = nodes removed in decreasing
  order of degree. The paper does not say whether degrees are recomputed after each removal, so
  both variants are computed (main curves: initial degrees; thin curves: recalculated degrees).
* **Observables.** d = average shortest-path length over all connected pairs (exact all-pairs
  BFS for the models and the Internet; BFS from 2,000 random sources for the WWW, following link
  directions); S = size of the largest cluster / N; ⟨s⟩ = mean size of all other clusters. S and
  ⟨s⟩ are obtained exactly for every f with a reverse union-find sweep.
* Model results are averages over 20 network realisations (the Internet: 20 random orders).

## Results versus the paper

| quantity | paper | this reproduction |
|---|---|---|
| Fig. 1: nodes reached by the 5 best connected nodes, exponential (130 nodes, 215 links) | 27% | 24.4 ± 2.3% neighbours (28.2% counting the 5 hubs themselves), mean ± s.d. of 2,000 networks |
| same, scale-free | "more than 60%" | 49.8 ± 5.0% (53.7% with the hubs) |
| Fig. 2a: d of the scale-free network under failure, f = 0 → 0.05 | unchanged | 5.02 → 5.14 (+2.5%) |
| scale-free under attack, f = 0.05 | "doubling its original value" (≈ 10.5 in the figure) | 5.02 → 11.65 (×2.3) |
| exponential, attack, f = 0 → 0.05 | ≈ 7 → 8 | 6.76 → 7.85 |
| exponential, failure, f = 0 → 0.05 | (erratum: curve was wrong) | 6.76 → 6.95 |
| d(f = 0): scale-free smaller than exponential | yes (≈ 5.5 vs ≈ 7) | yes (5.02 vs 6.76) |
| Fig. 2b: Internet, failure | unaffected up to 2.5% | 3.70 → 3.71 |
| Internet, attack, 2.5% removed | "d more than triples" | 3.70 → 16.6 at f = 0.02 (×4.5), 15.8 at 0.025 |
| Fig. 2c: WWW, d at f = 0 / under failure | ≈ 11.2, constant | 11.35, 11.0–11.4 |
| WWW under attack, f ≈ 0.02 | rises to ≈ 21 | 21.4 if ordered by total degree k_in + k_out; 13.6 if ordered by k_out |
| Fig. 3a: exponential network, attack threshold | f_c ≈ 0.28 | recalculated degrees: 0.27 (peak of ⟨s⟩), S < 1% at 0.29; initial degrees: 0.36 / 0.40 |
| exponential network, failure threshold | 0.28 in the original figure — **withdrawn by the authors' erratum** (Nature 409, 542) | 0.74 (peak of ⟨s⟩ ≈ 1.94), S < 1% at 0.755; percolation theory: 1 − 1/⟨k⟩ = 0.75 |
| ⟨s⟩ at the threshold (exponential) | ≈ 2 | 1.94 (failure), 2.47 (attack) |
| Fig. 3b: scale-free, failure | no threshold; S decreases slowly; tiny peak ⟨s⟩ ≈ 1.06 at f ≈ 0.75 | S = 0.80 / 0.46 / 0.07 at f = 0.18 / 0.45 / 0.75; ⟨s⟩ ≤ 1.39, weak maximum at f ≈ 0.80 |
| scale-free, attack threshold | f_c ≈ 0.18 | ⟨s⟩ peaks at 0.148; S < 5% at 0.151, S < 1% at 0.174 (recalculated degrees: 0.137 / 0.153) |
| Fig. 3c: Internet attack threshold | f_c ≈ 0.03 | 0.032 (peak of ⟨s⟩); S < 5% at 0.031 |
| Internet, failure | large cluster persists | S = 0.96 at f = 0.03, 0.86 at f = 0.1 |
| Fig. 3d: WWW, failure | large cluster survives, ⟨s⟩ ≈ 1.5 | S = 0.88 at f = 0.067, ⟨s⟩ ≈ 1.6–2 |
| WWW, attack | S collapses, f_c = 0.067, ⟨s⟩ peaks at ≈ 60 | S = 0.32 (k_out order) / 0.17 (total degree) at f = 0.067 and 0.16 / 0.005 at f = 0.12; **no peak of ⟨s⟩** (≤ 1.7) |
| Fig. 4: scale-free, attack, f = 0.05 | largest cluster ≈ 9,000, fragments of size 1–16 | 8,390; fragments up to 11 |
| attack, f = 0.18 | no large cluster, fragments 1–100 | largest 84 on average, fragments up to 61 |
| attack, f = 0.45 | single nodes and pairs | mean fragment 1.07, largest 4 |
| failure, f = 0.05 | only single and double nodes break off | fragments ≤ 2, large cluster 9,487 |
| failure, f = 0.18 | large cluster ≈ 8,000 + fragments of 1–5 | 8,036; fragments ≤ 4 |
| failure, f = 0.45 | large cluster persists, fragments ≤ 11 | 4,555; fragments ≤ 11 |
| size independence (N = 1,000 … 20,000) | curves overlap, d has a log-correction | thresholds 0.71–0.74 (E failure), 0.354–0.359 (E attack), 0.146–0.150 (SF attack); d(0) grows by ≈ 0.25–0.5 per doubling of N |

Figures: `figures/albert_fig1.png`, `albert_fig2.png`, `albert_fig3.png`, `albert_fig4.png`,
`albert_finite_size.png`; numbers: `results/albert_summary.json`.

![Fig. 2](figures/albert_fig2.png)
![Fig. 3](figures/albert_fig3.png)

## Where the reproduction differs from the paper

1. **Exponential network under random failure.** The published Fig. 3a puts the failure
   threshold at f ≈ 0.28, next to the attack curve. This reproduction gives 0.74 ≈ 1 − 1/⟨k⟩, the
   percolation value, and a diameter that grows only from 6.76 to 6.95 at f = 0.05. The authors
   themselves corrected this: *"the error tolerance curves for the exponential network were
   affected by a software error"* (Correction, Nature 409, 542, 2001). The qualitative message
   is unchanged (failure ≈ attack only in the sense that there is no hub to protect), but the
   exponential network is far more tolerant to failures than to attacks as well.
2. **Attack thresholds.** No single attack rule gives both published values: with recalculated
   degrees the exponential threshold (0.27–0.29) matches the paper's 0.28 but the scale-free one
   (0.14–0.15) is below 0.18; with initial degrees the scale-free network has S < 1% at 0.174
   but the exponential one only at 0.40. The published values are read off a figure, so the
   scale-free difference (0.15 vs 0.18) is within what the choice of criterion changes.
3. **WWW.** The diameter under attack reproduces the published curve (11 → 21) only when the
   documents are ordered by their total number of links; with the k_out order named in the
   caption of Fig. 3 it rises to 13.6. The fragmentation threshold f_c = 0.067 with ⟨s⟩ ≈ 60
   is **not reproduced**: with clusters defined as weakly connected components the largest
   cluster shrinks steadily and ⟨s⟩ stays below 2 for the k_out and the total-degree order
   (below 10 when ordering by k_in). The letter does not define a cluster for the directed
   graph, so I could not determine which definition produces the published peak.
4. Scale-free d(0) is 5.0 here against ≈ 5.5 read from Fig. 2a, and Fig. 1's 60% is 1–2 standard
   deviations above the ensemble mean found here (one realisation is shown in the paper).

---------------------------------------------------------------------------------------------

# Part B — Tian, Bashan, Shi & Liu (2017)

## What was implemented

* **Articulation points**: iterative Tarjan/Hopcroft lowpoint DFS, O(N + L).
* **GAPR** (greedy articulation points removal): all APs of the current network are removed
  simultaneously, repeated until none is left; records n_AP(t), n_GCC(t), the number of steps T,
  the layer of every removed node and the residual giant bicomponent (RGB).
* **APTA** (AP-targeted attack): repeatedly removes the AP that disconnects most nodes from the
  giant component; the destructivity of every AP comes out of one DFS (subtree sizes).
* **Analytical framework** (Methods of the paper and Supplementary Note 4): the probabilities
  α_t, β_t along a random link, n_AP(t, c), n_GCC(t, c), n_RGB(c), T(c) for Erdős–Rényi
  (Poisson) and static-model scale-free networks. The generalised exponential integral E_n(x)
  needed for the scale-free generating functions is implemented by series / continued fraction.
  The formulas for n_AP, n_GCC and n_RGB are in the supplement, which is not in this directory;
  they were taken from the authors' preprint arXiv:1609.00094 (Appendix B).
* **Model networks**: Erdős–Rényi G(N, L) and the static model of Goh et al. for λ = 4, 3, 2.5.
* **Real networks**: 59 freely available networks of the paper's data tables (12 of its 14
  categories) and their Erdős–Rényi and degree-preserving randomisations.

## Results versus the paper

| quantity | paper | this reproduction |
|---|---|---|
| **Fig. 1** 9/11 network | 62 nodes, 153 links | 62 nodes, 152 links (public version distributed by A. Clauset) |
| layers peeled off the giant component | 3 | 3 (giant component 62 → 47 → 28 → 26) |
| residual giant bicomponent | 26 nodes | 26 nodes |
| hijackers in the RGB | 16 of 19 | 16 of 19 |
| Fisher's exact test, two-tailed | P = 1.13 × 10⁻⁵ | P = 1.134 × 10⁻⁵ |
| **Fig. 2** power grid | ≈ 24% APs, almost no RGB | 24.9% APs, n_RGB = 0.004 |
| road networks | almost 20% APs, n_RGB ≈ 0.08 | 16.7–18.8% APs, n_RGB = 0.05–0.11 |
| food webs without any AP | 22 of 28 | 20 of the 22 available |
| RGB either very small or rather big | yes | 31 networks below 0.1, 26 above 0.6, 2 in between |
| Erdős–Rényi randomisation destroys n_AP and n_RGB | yes | correlation with the real values 0.42 (n_AP), 0.32 (n_RGB); mean abs. difference 0.057 and 0.43 |
| degree-preserving randomisation keeps them | yes | correlation 0.91 (n_AP), 0.97 (n_RGB); mean abs. difference 0.030 and 0.046 |
| real networks: slightly fewer APs / bigger RGB than degree-preserving counterparts | "most" | fewer APs in 28 of the 40 networks that have APs; RGB bigger in 31 of 40 |
| **Fig. 3** mean degree of the maximum of n_AP, Erdős–Rényi | c_AP = 1.41868… | 1.418681 (n_AP = 0.3270) |
| c_AP of scale-free networks exceeds 1.41868 | yes | 1.507 (λ = 4), 1.750 (λ = 3), 2.304 (λ = 2.5) |
| theory vs simulation, N = 10⁶ | error bars smaller than symbols | largest deviation of n_AP over all c: 2.9 × 10⁻⁴ (ER), 2.3 × 10⁻⁴ (λ = 4), 2.8 × 10⁻⁴ (λ = 3), 2.0 × 10⁻³ (λ = 2.5); s.e.m. ≤ 1.6 × 10⁻⁴ |
| **Fig. 4** RGB percolation threshold, Erdős–Rényi | c* = 3.39807… | 3.398073 |
| GCC percolation after t steps is continuous with β = 1 | β_GCC = 1 | 1.000 for t = 1 … 10; thresholds c*(t) = 1, 1.6946, 2.1242, 2.4077, …, 3.0983 (t = 10) |
| RGB transition is hybrid: jump plus square-root singularity | β_RGB = 1/2 | jump Δ = 0.3388, β_RGB = 0.503 |
| divergence of T(c) below and T̃(c) above c* | γ₋ = γ₊ = 1/2 | 0.503 and 0.504 |
| n_AP(t) at criticality | t⁻ᶻ, z = 2 | z = 1.984 (fit for 300 ≤ t ≤ 2500), η(t) → 1 |
| T(c) is finite below c* | staircase | T = 1, 2, 3, 5, 9, 18 at c = 0.5, 1.5, 2, 2.5, 3, 3.25; simulation (N = 10⁶): 1.06, 2.19, 3.12, 5.06, 9.56, 18.2 |
| **Fig. 5a** scale-free RGB thresholds | c*(λ) grows as λ decreases, jump grows | c* = 4.038, 5.503, 9.807 and Δ = 0.361, 0.398, 0.450 for λ = 4, 3, 2.5 |
| theory vs simulation of n_RGB(c), N = 10⁶ | agreement, except λ = 2.5 | largest deviation further than 0.25 from c*: 7 × 10⁻⁴ (ER), 9 × 10⁻⁴ (λ = 4), 2.7 × 10⁻³ (λ = 3), 0.05 (λ = 2.5); for λ = 2.5 the simulated transition lies between c = 9.51 and 9.66, below the theoretical 9.81 |
| n_RGB at c* is bimodal (Erdős–Rényi) | zero or a large finite value | 6,000 networks of N = 10⁵: 37.8% have no RGB, all others have n_RGB between 0.29 and 0.44 (mean 0.379), none in between; 300 networks of N = 10⁶: 39.7% without RGB, the others between 0.33 and 0.39 (mean 0.361), approaching the jump Δ = 0.339 of the infinite system |
| **Fig. 5b** phase diagram | three phases | c_p(λ) → 0 at λ = 3; c*(λ) = 3.70, 4.04, 5.50, 9.81, 97 for λ = 5, 4, 3, 2.5, 2.1; Erdős–Rényi limits 1, 1.695, 2.124, 3.398 |
| **AP-targeted attack** vs degree attack (first Results section) | APTA reduces the GCC fastest for small q | n_GCC after removing 5% of the nodes, APTA / adaptive degree: 0.87 / 0.92 (ER c = 4), 0.76 / 0.81 (SF λ = 3, c = 4), 0.10 / 0.53 (power grid), 0.49 / 0.73 (openflights), 0.79 / 0.88 (Gnutella08) |
| RGBs of GAPR and APTA overlap | yes | Jaccard index 0.994 (ER c = 4), 0.999 (SF λ = 3, c = 7), 1.0 (9/11 network) |

Figures: `figures/tian_fig1_terrorist_gapr.png`, `tian_fig2.png` … `tian_fig5.png`,
`tian_sim_vs_theory.png` (n_AP(t, c) and n_GCC(t, c) for t ≤ 10, all four ensembles),
`tian_rgb_finite_size.png`, `tian_apta.png`; numbers: `results/tian_summary.json`,
`tian_theory_summary.json`, `tian_real_networks.csv`, `tian_fig1_terrorist.json`, `tian_apta.json`.

![Fig. 1](figures/tian_fig1_terrorist_gapr.png)
![Fig. 3](figures/tian_fig3.png)
![Fig. 4](figures/tian_fig4.png)
![Fig. 5](figures/tian_fig5.png)
![Fig. 2](figures/tian_fig2.png)

## Where the reproduction differs from the paper

1. **Number of realisations.** The paper averages 128 networks of N = 10⁶. Here: 16 networks of
   N = 10⁶ for every (ensemble, c) and, separately, 128 networks of N = 10⁵ (which agree with the
   theory equally well: largest deviation of n_AP 3.5 × 10⁻⁴ for Erdős–Rényi). The N = 10⁶ run
   took 77 minutes on 20 cores; its standard errors are already below 2 × 10⁻⁴.
2. **Distribution at criticality** (inset of Fig. 5a). The paper uses 51,200 networks of N = 10⁶;
   here 6,000 networks of N = 10⁵ and 300 networks of N = 10⁶ (a critical network of 10⁶ nodes
   needs ≈ 150 GAPR passes).
3. **Real networks.** 59 networks instead of the paper's full collection: the protein-interaction
   and intra-organisational sets are not included, and two regulatory networks come from a
   different compilation of the same data. Randomised counterparts: 100 per network up to 10⁵
   links, 20 up to 10⁶ links, 5 above (the paper: 100 for all).
4. **9/11 network.** The public file has 152 links, one fewer than the paper states. The giant
   component is peeled in 3 steps as in the paper; a fourth step removes two APs of a small
   detached fragment and does not change the RGB.
5. **Scale-free networks with λ = 2.5.** Simulation and theory differ visibly near the RGB
   transition; the paper reports the same and attributes it to degree correlations of the
   static model.
6. The collective-influence attack that the supplement compares APTA with is not implemented.

---------------------------------------------------------------------------------------------

# Correctness checks and performance

`tests/test_kernels.py` compares every kernel with a slow reference on 400 random graphs
(components, APs against "remove the node and count components", GAPR, removal curves, distances,
attack orders, APTA, randomisation). `tests/test_theory.py` checks E_n(x) against scipy, the two
constants of the paper, and theory against one simulated network per ensemble.

Single-thread timings of the kernels on the laptop (`scripts/benchmark_kernels.py`,
`figures/perf_kernels.png`), Erdős–Rényi networks with ⟨k⟩ = 4, in nanoseconds per node + link:

| N | generator | components | articulation points | removal curve (all N steps) | full GAPR |
|---|---|---|---|---|---|
| 10³ | 17 | 3.9 | 7.8 | 11 | 81 (T = 4) |
| 10⁴ | 25 | 8.1 | 17 | 14 | 124 (T = 6) |
| 10⁵ | 25 | 9.9 | 26 | 20 | 342 (T = 12) |
| 10⁶ | 42 | 26 | 102 | 60 | 1,266 (T = 14) |

The step counts are linear in N + L; the time per element grows by a factor 3–10 between 10³
and 10⁶ because the arrays stop fitting into the CPU caches. One articulation-point pass over a
network of 10⁶ nodes and 2 × 10⁶ links takes 0.3 s; the exact all-pairs diameter of a
10⁴-node network takes 2.6 s; a GAPR run of an N = 10⁶ network takes from about one second to
half a minute depending on how close c is to c* (the number of passes diverges there).
