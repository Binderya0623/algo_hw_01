"""Paths and small helpers shared by the experiment scripts."""
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)


def res(name):
    return os.path.join(RESULTS, name)


def fig(name):
    return os.path.join(FIGURES, name)


def limit_threads():
    """Call before importing numba in worker-pool scripts: one thread per process."""
    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
