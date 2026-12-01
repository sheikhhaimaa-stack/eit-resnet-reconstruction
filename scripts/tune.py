"""Capacity/epoch tuning on the VALIDATION split only (test split untouched)."""
import sys, time, numpy as np
from models import ResMLP, metrics, add_noise
d = np.load("data.npz")
dV, Y, J = d["dV"], d["Y"], d["J"]
tr, va = slice(0, 16000), slice(16000, 18000)
scale = float(dV[tr].std())
width, blocks, epochs, lr = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
rng = np.random.default_rng(5)
net = ResMLP(208, Y.shape[1], width=width, n_blocks=blocks, seed=0)
t = time.time()
net.fit(dV[tr], Y[tr], J, beta=0.0, epochs=epochs, scale=scale, lr=lr)
res = [metrics(net.predict(add_noise(dV[va], s, rng), scale), Y[va]) for s in (20, 30, 40, 60)]
trn = metrics(net.predict(add_noise(dV[:2000], 40, rng), scale), Y[:2000])
print(f"w{width} b{blocks} ep{epochs} lr{lr}: {time.time()-t:.0f}s  val(CC,RIE) @20/30/40/60 = "
      + " ".join(f"({c:.3f},{r:.3f})" for c, r in res) + f" | train@40 ({trn[0]:.3f},{trn[1]:.3f})")
