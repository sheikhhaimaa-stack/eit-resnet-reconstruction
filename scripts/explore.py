import time, numpy as np
from models import ResMLP, Tikhonov, metrics, add_noise
d = np.load("data.npz")
dV, Y, J = d["dV"], d["Y"], d["J"]
tr, va = slice(0, 16000), slice(16000, 18000)
scale = float(dV[tr].std())
rng = np.random.default_rng(5)
for kind in ("I", "NOSER"):
    T = Tikhonov(J, kind)
    for snr in (20, 40):
        v = add_noise(dV[va], snr, rng)
        lam = T.tune(v, Y[va])
        print(f"Tikhonov-{kind} SNR {snr}: lam_rel {lam:.1e}  CC/RIE {metrics(T.predict(v, lam), Y[va])}")
net = ResMLP(208, Y.shape[1], seed=0)
t = time.time()
net.fit(dV[tr], Y[tr], J, beta=0.0, epochs=40, scale=scale, log=print, dV_val=add_noise(dV[va], 30, rng), Y_val=Y[va])
print("time", time.time() - t)
for snr in (20, 30, 40, 60):
    print(snr, metrics(net.predict(add_noise(dV[va], snr, rng), scale), Y[va]))
