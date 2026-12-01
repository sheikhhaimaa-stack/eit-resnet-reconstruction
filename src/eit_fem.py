"""Minimal 2-D EIT forward model (P1 finite elements, point electrodes).

Written from scratch with numpy/scipy because pyEIT could not be installed.
Unit disk, 16 electrodes, adjacent drive / adjacent measurement (13 x 16 = 208
voltage differences per frame).  Point-electrode model, NOT the complete
electrode model.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

N_EL = 16
GRID = 24            # reconstruction image is GRID x GRID pixels
MASK_R = 0.95        # pixels with centre radius <= MASK_R are used


class Mesh:
    def __init__(self, n_rings, n_boundary):
        pts = [(0.0, 0.0)]
        for i in range(1, n_rings + 1):
            r = i / n_rings
            n = n_boundary if i == n_rings else max(6, int(round(n_boundary * r)))
            th = 2 * np.pi * np.arange(n) / n
            pts += list(zip(r * np.cos(th), r * np.sin(th)))
        self.pts = np.array(pts)
        self.tri = Delaunay(self.pts)
        self.simp = self.tri.simplices
        self.n_nodes = len(self.pts)
        self.n_elem = len(self.simp)
        self.n_boundary = n_boundary
        first_b = self.n_nodes - n_boundary
        step = n_boundary // N_EL
        self.el_nodes = first_b + step * np.arange(N_EL)   # same angles on every mesh
        P = self.pts[self.simp]                              # (E,3,2)
        self.centroids = P.mean(axis=1)
        x, y = P[:, :, 0], P[:, :, 1]
        b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
        c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
        area = 0.5 * np.abs(x[:, 0] * b[:, 0] + x[:, 1] * b[:, 1] + x[:, 2] * b[:, 2])
        self.Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area[:, None, None])
        self.rows = np.repeat(self.simp, 3, axis=1).ravel()
        self.cols = np.tile(self.simp, (1, 3)).ravel()
        # drive patterns: electrode k -> k+1
        B = np.zeros((self.n_nodes, N_EL))
        for k in range(N_EL):
            B[self.el_nodes[k], k] += 1.0
            B[self.el_nodes[(k + 1) % N_EL], k] -= 1.0
        self.B = B

    def solve(self, sigma):
        """Potentials U (n_nodes, 16) for element conductivities sigma (E,)."""
        data = (sigma[:, None, None] * self.Ke).ravel()
        K = sp.coo_matrix((data, (self.rows, self.cols)),
                          shape=(self.n_nodes, self.n_nodes)).tocsc()
        Kr = K[1:, 1:]                         # node 0 (centre) grounded
        lu = splu(Kr)
        U = np.zeros((self.n_nodes, N_EL))
        U[1:] = lu.solve(self.B[1:])
        return U


# measurement index list: (drive k, measured pair m) with m not touching k or k+1
MEAS = np.array([(k, m) for k in range(N_EL) for m in range(N_EL)
                 if m not in (k, (k + 1) % N_EL, (k - 1) % N_EL)])
assert len(MEAS) == 208


def voltages(mesh, U):
    e = mesh.el_nodes
    k, m = MEAS[:, 0], MEAS[:, 1]
    return U[e[m], k] - U[e[(m + 1) % N_EL], k]


def jacobian_elem(mesh, sigma=None):
    """Sensitivity of the 208 voltages to element conductivities, J (208, E)."""
    if sigma is None:
        sigma = np.ones(mesh.n_elem)
    U = mesh.solve(sigma)
    ue = U[mesh.simp]                                     # (E,3,16)
    A = np.einsum('eia,eij,ejb->eab', ue, mesh.Ke, ue)    # a = measure pair, b = drive
    return -A[:, MEAS[:, 1], MEAS[:, 0]].T                # (208, E)


def pixel_grid():
    xs = (np.arange(GRID) + 0.5) / GRID * 2 - 1
    X, Y = np.meshgrid(xs, xs)             # row = y index
    pix = np.stack([X.ravel(), Y.ravel()], 1)
    mask = np.hypot(pix[:, 0], pix[:, 1]) <= MASK_R
    return pix, mask


def pixel_map(mesh):
    """M (E, P_in_mask): element value = mean of the pixels it contains."""
    pix, mask = pixel_grid()
    idx = np.where(mask)[0]
    pin = pix[idx]
    s = mesh.tri.find_simplex(pin)
    M = np.zeros((mesh.n_elem, len(idx)))
    for p, e in enumerate(s):
        if e >= 0:
            M[e, p] = 1.0
    empty = np.where(M.sum(1) == 0)[0]
    for e in empty:                         # element with no pixel -> nearest pixel
        p = np.argmin(((pin - mesh.centroids[e]) ** 2).sum(1))
        M[e, p] = 1.0
    M /= M.sum(1, keepdims=True)
    return M


def jacobian_pixel(mesh):
    return jacobian_elem(mesh) @ pixel_map(mesh)          # (208, P)
