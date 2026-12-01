"""Baselines (Tikhonov) and a residual MLP with hand-written backprop (numpy only).

NOTE: torch is not available in this environment, so the 'ResNet' is a fully
connected residual network (residual blocks of Linear-ReLU-Linear), not a
convolutional ResNet.
"""
import numpy as np


# ----------------------------------------------------------------- metrics
def metrics(pred, y):
    pc = pred - pred.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    cc = (pc * yc).sum(1) / (np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1) + 1e-12)
    rie = np.linalg.norm(pred - y, axis=1) / np.linalg.norm(y, axis=1)
    return float(cc.mean()), float(rie.mean())


def add_noise(dV, snr_db, rng):
    """Per-sample SNR: noise std = rms(clean dV) / 10^(SNR/20)."""
    snr = np.broadcast_to(np.asarray(snr_db, float), (len(dV),))
    rms = np.sqrt((dV ** 2).mean(1))
    std = rms / 10 ** (snr / 20)
    return dV + std[:, None] * rng.standard_normal(dV.shape)


# ---------------------------------------------------------------- Tikhonov
class Tikhonov:
    """dsigma = R^-1 J^T (J R^-1 J^T + lam I)^-1 dV, R=I or NOSER diag(J^T J)."""

    def __init__(self, J, kind="I"):
        self.J = J
        if kind == "I":
            self.Rinv = np.ones(J.shape[1])
        else:
            d = (J ** 2).sum(0)
            self.Rinv = 1.0 / (d + 1e-3 * d.max())
        self.A = (J * self.Rinv) @ J.T
        self.scale = np.trace(self.A) / len(self.A)

    def predict(self, dV, lam_rel):
        lam = lam_rel * self.scale
        z = np.linalg.solve(self.A + lam * np.eye(len(self.A)), dV.T)
        return (self.Rinv[:, None] * (self.J.T @ z)).T

    def tune(self, dV_val, y_val, grid=np.logspace(-8, 1, 28)):
        best = max(grid, key=lambda g: metrics(self.predict(dV_val, g), y_val)[0] -
                   0.1 * metrics(self.predict(dV_val, g), y_val)[1])
        return float(best)


# ------------------------------------------------------------ residual MLP
class ResMLP:
    def __init__(self, n_in, n_out, width=256, n_blocks=4, seed=0):
        r = np.random.default_rng(seed)
        he = lambda a, b: (r.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        self.p = {"W0": he(n_in, width), "b0": np.zeros(width, np.float32)}
        for i in range(n_blocks):
            self.p[f"W1_{i}"] = he(width, width)
            self.p[f"b1_{i}"] = np.zeros(width, np.float32)
            self.p[f"W2_{i}"] = (he(width, width) * 0.3).astype(np.float32)
            self.p[f"b2_{i}"] = np.zeros(width, np.float32)
        self.p["Wo"] = (he(width, n_out) * 0.5).astype(np.float32)
        self.p["bo"] = np.zeros(n_out, np.float32)
        self.nb = n_blocks
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x, cache=False):
        p = self.p
        h = x @ p["W0"] + p["b0"]
        saved = []
        for i in range(self.nb):
            a = h @ p[f"W1_{i}"] + p[f"b1_{i}"]
            z = np.maximum(a, 0)
            h_new = h + z @ p[f"W2_{i}"] + p[f"b2_{i}"]
            if cache:
                saved.append((h, a, z))
            h = h_new
        out = h @ p["Wo"] + p["bo"]
        return (out, (x, saved, h)) if cache else out

    def backward(self, dout, c):
        p, g = self.p, {}
        x, saved, hL = c
        g["Wo"] = hL.T @ dout
        g["bo"] = dout.sum(0)
        dh = dout @ p["Wo"].T
        for i in reversed(range(self.nb)):
            h, a, z = saved[i]
            g[f"W2_{i}"] = z.T @ dh
            g[f"b2_{i}"] = dh.sum(0)
            dz = dh @ p[f"W2_{i}"].T
            da = dz * (a > 0)
            g[f"W1_{i}"] = h.T @ da
            g[f"b1_{i}"] = da.sum(0)
            dh = dh + da @ p[f"W1_{i}"].T
        g["W0"] = x.T @ dh
        g["b0"] = dh.sum(0)
        return g

    def adam(self, g, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)

    def fit(self, dV_clean, Y, J, beta, epochs, scale, snr_range=(15, 60), bs=128,
            lr=1e-3, seed=0, log=None, dV_val=None, Y_val=None, consistency_on="noisy"):
        """Minimise  mean_p (out-y)^2 + beta * mean_m (J out - v)^2  (v = network input).

        consistency_on: 'noisy' -> v is the noisy input voltage (realistic),
                        'clean' -> v is the noise-free voltage (oracle ablation).
        """
        rng = np.random.default_rng(seed)
        Jn = (J / scale).astype(np.float32)
        N = len(dV_clean)
        steps = epochs * (N // bs)
        step = 0
        for ep in range(epochs):
            snr = rng.uniform(*snr_range, size=N)
            noisy = add_noise(dV_clean, snr, rng)
            X = (noisy / scale).astype(np.float32)
            Vt = X if consistency_on == "noisy" else (dV_clean / scale).astype(np.float32)
            perm = rng.permutation(N)
            tot = 0.0
            for s in range(0, N - bs + 1, bs):
                idx = perm[s:s + bs]
                x, y, vt = X[idx], Y[idx].astype(np.float32), Vt[idx]
                out, c = self.forward(x, cache=True)
                e = out - y
                loss = (e ** 2).mean()
                dout = 2.0 * e / e.size
                if beta > 0:
                    r = out @ Jn.T - vt
                    loss += beta * (r ** 2).mean()
                    dout += (2.0 * beta / r.size) * (r @ Jn)
                self.adam(self.backward(dout, c), lr * 0.5 * (1 + np.cos(np.pi * step / steps)))
                step += 1
                tot += loss
            if log and (ep % 10 == 0 or ep == epochs - 1):
                msg = f"  epoch {ep+1:3d}/{epochs} train loss {tot/(N//bs):.5f}"
                if dV_val is not None:
                    cc, rie = metrics(self.predict(dV_val, scale), Y_val)
                    msg += f"  val CC {cc:.3f} RIE {rie:.3f}"
                log(msg)

    def predict(self, dV, scale):
        return self.forward((dV / scale).astype(np.float32)).astype(np.float64)
