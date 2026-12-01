"""Train one residual MLP and evaluate on val/test/OOD at several SNRs.

usage: python train_one.py TAG BETA SEED [noisy|clean]
Splits: train 0:16000, val 16000:18000, test 18000:20000 (in-distribution);
OOD = separate set with unseen shapes (triangle, L-shape).
"""
import sys, json, time, os, numpy as np
from models import ResMLP, metrics, add_noise
import os
from _paths import ROOT, DATA, RESULTS, LOGS, DOCS

tag, beta, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
cons = sys.argv[4] if len(sys.argv) > 4 else "noisy"
SNRS = (20, 30, 40, 60)
d = np.load(DATA)
dV, Y, J = d["dV"], d["Y"], d["J"]
tr, va, te = slice(0, 16000), slice(16000, 18000), slice(18000, 20000)
scale = float(dV[tr].std())
t0 = time.time()
logf = open(os.path.join(LOGS, f"{tag}.log"), "w")
def log(m):
    logf.write(m + "\n"); logf.flush()
net = ResMLP(208, Y.shape[1], width=256, n_blocks=4, seed=seed)
net.fit(dV[tr], Y[tr], J, beta=beta, epochs=100, scale=scale, seed=seed, log=log,
        dV_val=add_noise(dV[va], 30, np.random.default_rng(99)), Y_val=Y[va], consistency_on=cons)
out = {"tag": tag, "beta": beta, "seed": seed, "consistency_on": cons, "train_sec": time.time() - t0,
       "val": {}, "test": {}, "ood": {}}
for name, (X, T, nseed) in {"val": (dV[va], Y[va], 99), "test": (dV[te], Y[te], 1234),
                            "ood": (d["dV_ood"], d["Y_ood"], 4321)}.items():
    for s in SNRS:
        rng = np.random.default_rng(nseed + s)       # identical noisy sets for every method
        cc, rie = metrics(net.predict(add_noise(X, s, rng), scale), T)
        out[name][str(s)] = {"cc": cc, "rie": rie}
        log(f"{name} SNR {s}: CC {cc:.4f} RIE {rie:.4f}")
# results dir ensured by _paths
json.dump(out, open(os.path.join(RESULTS, f"{tag}.json"), "w"), indent=1)
