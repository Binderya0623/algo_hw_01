# Notes for working in this repository

Two homework tasks, each a paper reproduction with its own report (`1/README.md`, `2/README.md`).

## Environment
- Python: project-local venv `.venv/` (system Python is externally managed):
  `python3 -m venv .venv && .venv/bin/pip install -r 1/requirements.txt`
- C++17, CMake >= 3.12 (g++ 13 on Linux; also builds with MSYS2/MinGW g++ on Windows).

## Verification commands
- Task 1 (Python, `1/`):
  `../.venv/bin/python tests/test_kernels.py && ../.venv/bin/python tests/test_theory.py`
- Task 2 (C++, `2/`):
  `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 && ./build/test_separator 400`
- Everything for task 2 (tests, experiments, figures): `2/run_all.sh [max_n]`

## Conventions
- `1/netrepro/` holds all graph algorithms (numba-compiled plain Python, no network library);
  `1/scripts/` has one script per experiment writing to `1/results/` and `1/figures/`.
- Downloaded data sets live in `1/data/raw/` (git-ignored, re-create with `1/scripts/fetch_data.py`).
- Long Monte-Carlo scripts take `--workers`; they set one numba thread per process.
- Timing benchmarks (`2/build/lt_bench scaling`) must run on an otherwise idle machine.
