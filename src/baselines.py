"""Tikhonov baselines. lambda is tuned per SNR on the validation split only,
then applied unchanged to test / OOD (same noisy sets as the networks)."""
import json, os, numpy as np
from models import Tikhonov, metrics, add_noise
import os
from _paths import ROOT, DATA, RESULTS, LOGS, DOCS

d = np.load(DATA)
dV, Y, J = d["dV"], d["Y"], d["J"]
va, te = slice(16000, 18000), slice(18000, 20000)
SNRS = (20, 30, 40, 60)
out = {}
for kind, name in (("I", "tikhonov_I"), ("NOSER", "tikhonov_NOSER")):
    T = Tikhonov(J, kind)
    out[name] = {"lam_rel": {}, "val": {}, "test": {}, "ood": {}}
    for s in SNRS:
        lam = T.tune(add_noise(dV[va], s, np.random.default_rng(99 + s)), Y[va])
        out[name]["lam_rel"][str(s)] = lam
        for split, (X, Tg, nseed) in {"val": (dV[va], Y[va], 99), "test": (dV[te], Y[te], 1234),
                                      "ood": (d["dV_ood"], d["Y_ood"], 4321)}.items():
            noisy = add_noise(X, s, np.random.default_rng(nseed + s))
            cc, rie = metrics(T.predict(noisy, lam), Tg)
            out[name][split][str(s)] = {"cc": cc, "rie": rie}
# results dir ensured by _paths
json.dump(out, open(os.path.join(RESULTS, "baselines.json"), "w"), indent=1)
for n, r in out.items():
    print(n, {s: (round(r["test"][s]["cc"], 3), round(r["test"][s]["rie"], 3)) for s in r["test"]})
