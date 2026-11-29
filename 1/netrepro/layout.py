"""Force-directed (Fruchterman-Reingold) layout for drawing small networks."""
import numpy as np


def spring_layout(n, src, dst, iters=400, seed=0, gravity=0.6):
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 2)) - 0.5
    k = 1.0 / np.sqrt(n)
    temp = 0.1
    src = np.asarray(src)
    dst = np.asarray(dst)
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(-1))
        np.fill_diagonal(dist, 1.0)
        dist = np.maximum(dist, 1e-3)
        disp = (delta * (k * k / dist ** 2)[:, :, None]).sum(1)          # repulsion
        d = pos[src] - pos[dst]
        dl = np.maximum(np.sqrt((d ** 2).sum(-1)), 1e-3)
        f = d * (dl / k)[:, None]                                        # attraction
        np.subtract.at(disp, src, f)
        np.add.at(disp, dst, f)
        disp -= gravity * pos * np.sqrt((pos ** 2).sum(-1))[:, None] / k * 0.1   # keeps components together
        length = np.maximum(np.sqrt((disp ** 2).sum(-1)), 1e-9)
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        temp *= 0.99
    pos -= pos.mean(0)
    pos /= np.abs(pos).max()
    return pos
