"""Sanity checks: Jacobian vs finite differences; fine-mesh vs coarse-mesh linearisation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from eit_fem import Mesh, voltages, jacobian_elem

rng = np.random.default_rng(0)
coarse = Mesh(10, 64)
J = jacobian_elem(coarse)
V0 = voltages(coarse, coarse.solve(np.ones(coarse.n_elem)))
print("coarse mesh: nodes", coarse.n_nodes, "elements", coarse.n_elem, "J", J.shape)

# 1. finite-difference check of the adjoint Jacobian (same mesh, small perturbation)
d = 1e-4 * rng.standard_normal(coarse.n_elem)
dV_nl = voltages(coarse, coarse.solve(1 + d)) - V0
dV_lin = J @ d
rel = np.linalg.norm(dV_nl - dV_lin) / np.linalg.norm(dV_nl)
print(f"[1] FD check relative error (should be ~1e-4 or lower): {rel:.2e}")
assert rel < 1e-3

# 2. linearisation error for a big circular inclusion, fine mesh data vs J on coarse mesh
fine = Mesh(32, 192)
print("fine mesh: nodes", fine.n_nodes, "elements", fine.n_elem)
Vf0 = voltages(fine, fine.solve(np.ones(fine.n_elem)))
for contrast in (0.1, 0.3, 0.6):
    sf = np.ones(fine.n_elem)
    sf[np.hypot(fine.centroids[:, 0] - 0.3, fine.centroids[:, 1]) < 0.25] += contrast
    dVf = voltages(fine, fine.solve(sf)) - Vf0
    sc = np.ones(coarse.n_elem)
    sc[np.hypot(coarse.centroids[:, 0] - 0.3, coarse.centroids[:, 1]) < 0.25] += contrast
    dVc_nl = voltages(coarse, coarse.solve(sc)) - V0
    dVc_lin = J @ (sc - 1)
    print(f"[2] contrast {contrast:.1f}: corr(fine dV, coarse-linear dV) = "
          f"{np.corrcoef(dVf, dVc_lin)[0,1]:.3f}, corr(fine, coarse-nonlinear) = "
          f"{np.corrcoef(dVf, dVc_nl)[0,1]:.3f}, "
          f"rel. norm ratio fine/coarse-linear = {np.linalg.norm(dVf)/np.linalg.norm(dVc_lin):.2f}")
print("ALL CHECKS PASSED")
