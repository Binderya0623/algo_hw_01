#!/bin/bash
# Build, test, run every experiment and draw the figures.
#   ./run_all.sh [max_n for the scaling experiment, default 4096000]
set -euo pipefail
cd "$(dirname "$0")"
MAXN="${1:-4096000}"
PY="${PYTHON:-../.venv/bin/python}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j 4 | grep -E "warning|error" || true

./build/test_separator 400

mkdir -p results/examples figures
./build/lt_bench dump    results/examples/
./build/lt_bench grid    results/theorem6_grid.csv 5
./build/lt_bench fe      results/theorem5_finite_element.csv 1100000
./build/lt_bench half    results/corollary3_half.csv 1100000
./build/lt_bench costs   results/theorem4_costs.csv 50000 25
./build/lt_bench roots   results/roots.csv 100000 300
./build/lt_bench scaling results/scaling.csv "$MAXN" 5     # timing: run on an otherwise idle machine

"$PY" scripts/plot_results.py > /dev/null
echo "figures written to $(pwd)/figures, numbers to results/summary.json"
