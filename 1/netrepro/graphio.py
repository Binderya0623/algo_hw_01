"""Loading of the public datasets and helpers to build simple graphs."""
import gzip
import io
import os
import tarfile
import zipfile

import numpy as np

from .kernels import build_csr

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
CACHE = os.path.join(HERE, "..", "data", "cache")


def simplify(u, v):
    """Relabel nodes to 0..n-1 and return the simple undirected graph
    (self-loops, link directions and multiple links removed)."""
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    ids, inv = np.unique(np.concatenate([u, v]), return_inverse=True)
    n = len(ids)
    u, v = inv[: len(u)], inv[len(u):]
    keep = u != v
    lo = np.minimum(u[keep], v[keep])
    hi = np.maximum(u[keep], v[keep])
    key = np.unique(lo * n + hi)
    return n, (key // n).astype(np.int32), (key % n).astype(np.int32), ids


def csr(n, src, dst, undirected=True):
    return build_csr(n, np.ascontiguousarray(src, dtype=np.int32),
                     np.ascontiguousarray(dst, dtype=np.int32), undirected)


def _parse_edge_text(text):
    arr = np.loadtxt(io.StringIO(text), dtype=np.int64, comments="#", usecols=(0, 1), ndmin=2)
    return arr[:, 0], arr[:, 1]


def read_snap(name):
    """Raw (possibly directed) edge list of a SNAP .txt.gz file, cached as .npy."""
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, name + ".npy")
    if os.path.exists(cache):
        a = np.load(cache)
        return a[0], a[1]
    path = os.path.join(RAW, "snap", name + ".txt.gz")
    with gzip.open(path, "rt") as f:
        u, v = _parse_edge_text(f.read())
    np.save(cache, np.vstack([u, v]))
    return u, v


def read_ns(dataset, net):
    """Edge list (+ node table lines) of a Netzschleuder csv.zip file."""
    path = os.path.join(RAW, "ns", f"{dataset}__{net}.csv.zip")
    with zipfile.ZipFile(path) as z:
        edges = z.read("edges.csv").decode()
        nodes = z.read("nodes.csv").decode()
    rows = [ln.split(",")[:2] for ln in edges.splitlines() if ln and not ln.startswith("#")]
    arr = np.array(rows, dtype=np.int64)
    return arr[:, 0], arr[:, 1], nodes


def read_as733():
    """All daily AS-level Internet graphs of the SNAP 'as-733' collection:
    list of (file name, u, v)."""
    out = []
    with tarfile.open(os.path.join(RAW, "snap", "as-733.tar.gz")) as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            if not member.isfile():
                continue
            text = tar.extractfile(member).read().decode()
            u, v = _parse_edge_text(text)
            out.append((os.path.basename(member.name), u, v))
    return out
