"""Generate simulated EIT datasets.

Data are produced on a FINE mesh (6144 elements) with the nonlinear forward
solver; the Jacobian used by the reconstruction methods lives on a COARSE mesh
(640 elements) -> avoids the 'inverse crime'.  Targets are 24x24 pixel images
of the conductivity change (sigma - 1), evaluated analytically at pixel centres.

Training shapes : circle, ellipse, rectangle (1-3 per sample)
OOD test shapes : triangle, L-shape (never seen in training)
"""
import sys, time
import numpy as np
from multiprocessing import Pool
from eit_fem import Mesh, voltages, jacobian_pixel, pixel_grid
import os
from _paths import ROOT, DATA, RESULTS, LOGS, DOCS

IN_KINDS = ("circle", "ellipse", "rect")
OOD_KINDS = ("triangle", "lshape")


def rot(p, c, ang):
    ca, sa = np.cos(ang), np.sin(ang)
    d = p - c
    return np.stack([ca * d[:, 0] + sa * d[:, 1], -sa * d[:, 0] + ca * d[:, 1]], 1)


def inside(kind, prm, p):
    c, ang = prm["c"], prm["ang"]
    q = rot(p, c, ang)
    x, y = q[:, 0], q[:, 1]
    if kind == "circle":
        return x ** 2 + y ** 2 <= prm["a"] ** 2
    if kind == "ellipse":
        return (x / prm["a"]) ** 2 + (y / prm["b"]) ** 2 <= 1
    if kind == "rect":
        return (np.abs(x) <= prm["a"]) & (np.abs(y) <= prm["b"])
    if kind == "triangle":              # equilateral, circumradius a
        a = prm["a"]
        return (y >= -a / 2) & (np.sqrt(3) * x + y <= a) & (-np.sqrt(3) * x + y <= a)
    if kind == "lshape":                # union of two bars inside a 2a x 2a box
        a = prm["a"]
        bar1 = (np.abs(x + a / 2) <= a / 2) & (np.abs(y) <= a)
        bar2 = (np.abs(x) <= a) & (np.abs(y + a / 2) <= a / 2)
        return bar1 | bar2
    raise ValueError(kind)


def random_sample(rng, kinds):
    shapes = []
    for _ in range(rng.integers(1, 4)):
        kind = kinds[rng.integers(len(kinds))]
        r = 0.6 * np.sqrt(rng.random())
        t = 2 * np.pi * rng.random()
        prm = dict(c=np.array([r * np.cos(t), r * np.sin(t)]), ang=2 * np.pi * rng.random(),
                   a=rng.uniform(0.12, 0.3), b=rng.uniform(0.08, 0.25))
        contrast = rng.choice([-1, 1]) * rng.uniform(0.2, 0.6)
        shapes.append((kind, prm, contrast))
    return shapes


def render(shapes, pts):
    d = np.zeros(len(pts))
    for kind, prm, contrast in shapes:
        d[inside(kind, prm, pts)] = contrast
    return d


_state = {}


def _init():
    _state["fine"] = Mesh(32, 192)
    f = _state["fine"]
    _state["V0"] = voltages(f, f.solve(np.ones(f.n_elem)))
    pix, mask = pixel_grid()
    _state["pix"] = pix[mask]


def _work(args):
    seed, n, kinds = args
    rng = np.random.default_rng(seed)
    f, V0, pix = _state["fine"], _state["V0"], _state["pix"]
    dV = np.zeros((n, 208))
    Y = np.zeros((n, len(pix)))
    for i in range(n):
        shapes = random_sample(rng, kinds)
        sig = 1 + render(shapes, f.centroids)
        dV[i] = voltages(f, f.solve(sig)) - V0
        Y[i] = render(shapes, pix)
    return dV, Y


def generate(n, kinds, seed, chunks=40):
    per = [n // chunks + (1 if i < n % chunks else 0) for i in range(chunks)]
    jobs = [(seed * 1000 + i, per[i], kinds) for i in range(chunks)]
    with Pool(2, initializer=_init) as pool:
        out = pool.map(_work, jobs)
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


if __name__ == "__main__":
    n_in = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    n_ood = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    t0 = time.time()
    dV, Y = generate(n_in, IN_KINDS, seed=1)
    print(f"in-distribution: {dV.shape} in {time.time()-t0:.0f}s", flush=True)
    dVo, Yo = generate(n_ood, OOD_KINDS, seed=2)
    print(f"OOD: {dVo.shape} in {time.time()-t0:.0f}s", flush=True)
    J = jacobian_pixel(Mesh(10, 64))
    pix, mask = pixel_grid()
    np.savez_compressed(DATA, dV=dV, Y=Y, dV_ood=dVo, Y_ood=Yo, J=J, mask=mask)
    print("saved data.npz  J", J.shape, "pixels in mask", int(mask.sum()))
