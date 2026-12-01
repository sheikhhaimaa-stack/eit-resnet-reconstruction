"""Numerical gradient check of ResMLP.backward including the consistency term (float64)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from models import ResMLP

rng = np.random.default_rng(0)
net = ResMLP(20, 12, width=16, n_blocks=2, seed=1)
for k in net.p:
    net.p[k] = net.p[k].astype(np.float64) + 0.05 * rng.standard_normal(net.p[k].shape)
x, y = rng.standard_normal((8, 20)), rng.standard_normal((8, 12))
Jn = rng.standard_normal((20, 12)); beta = 0.7


def loss():
    out = net.forward(x)
    return ((out - y) ** 2).mean() + beta * ((out @ Jn.T - x) ** 2).mean()


out, c = net.forward(x, cache=True)
dout = 2 * (out - y) / out.size + (2 * beta / (out @ Jn.T).size) * ((out @ Jn.T - x) @ Jn)
g = net.backward(dout, c)
worst = 0
for k in net.p:
    flat = net.p[k].reshape(-1)
    for i in rng.choice(flat.size, min(5, flat.size), replace=False):
        old = flat[i]; h = 1e-6
        flat[i] = old + h; lp = loss()
        flat[i] = old - h; lm = loss()
        flat[i] = old
        num = (lp - lm) / (2 * h)
        ana = g[k].reshape(-1)[i]
        worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-12))
print("worst relative gradient error:", worst)
assert worst < 1e-5
print("GRADIENT CHECK PASSED")
