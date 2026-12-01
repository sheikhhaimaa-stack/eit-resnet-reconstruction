"""Generate output figures: CC vs SNR curves and sample reconstructions."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models import ResMLP, Tikhonov, metrics, add_noise
import os
from _paths import ROOT, DATA, RESULTS, LOGS, DOCS

plt.rcParams.update({"font.size": 10, "figure.dpi": 130})
SNRS = [20, 30, 40, 60]
d = np.load(DATA)
dV, Y, J, mask = d["dV"], d["Y"], d["J"], d["mask"]
tr, va, te = slice(0, 16000), slice(16000, 18000), slice(18000, 20000)
scale = float(dV[tr].std())
base = json.load(open(os.path.join(RESULTS, "baselines.json")))


def collect(pat, split):
    import glob
    out = {s: [] for s in SNRS}
    for f in sorted(glob.glob(os.path.join(RESULTS, f"{pat}.json"))):
        r = json.load(open(f))[split]
        for s in SNRS:
            out[s].append(r[str(s)]["cc"])
    return {s: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0) for s, v in out.items()}


# ---- Figure 1: CC vs SNR, in-distribution and OOD side by side
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, split, title in zip(axes, ("test", "ood"),
                            ("In-distribution test", "Unseen shapes (triangles / L-shapes)")):
    methods = [
        ("Tikhonov (identity)", [base["tikhonov_I"][split][str(s)]["cc"] for s in SNRS], None, "o-", "#888"),
        ("Tikhonov (NOSER)", [base["tikhonov_NOSER"][split][str(s)]["cc"] for s in SNRS], None, "s-", "#555"),
    ]
    for pat, name, marker, col in (("b0_s*", "Residual MLP (beta=0)", "D-", "#1f77b4"),
                                   ("bstar_s*", "Residual MLP + consistency (beta=0.01)", "^-", "#d62728")):
        stats = collect(pat, split)
        mean = [stats[s][0] for s in SNRS]; std = [stats[s][1] for s in SNRS]
        methods.append((name, mean, std, marker, col))
    for name, mean, std, mk, col in methods:
        if std is None:
            ax.plot(SNRS, mean, mk, color=col, label=name, markersize=6, linewidth=1.6)
        else:
            ax.errorbar(SNRS, mean, yerr=std, fmt=mk, color=col, label=name, markersize=6, linewidth=1.6, capsize=3)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Image correlation (CC)")
    ax.set_title(title)
    ax.set_xticks(SNRS)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.6, 0.9)
    ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(DOCS, "cc_vs_snr.png"), bbox_inches="tight")
plt.close()
print("wrote docs/cc_vs_snr.png")


# ---- Figure 2: beta sweep on validation
fig, ax = plt.subplots(figsize=(5.2, 3.6))
betas, means = [], []
for b in ("0", "0.01", "0.1", "1"):
    r = json.load(open(os.path.join(RESULTS, f"b{b}_s0.json")))["val"]
    betas.append(float(b)); means.append(np.mean([r[s]["cc"] for s in ("20", "30", "40", "60")]))
ax.plot([max(1e-4, b) for b in betas], means, "o-", color="#d62728", markersize=7)
ax.set_xscale("symlog", linthresh=1e-3)
ax.set_xlabel("beta (consistency weight)")
ax.set_ylabel("Validation CC (mean over SNRs)")
ax.set_title("Measurement-consistency weight sweep (seed 0)")
ax.grid(True, alpha=0.3)
for x, y in zip(betas, means):
    ax.annotate(f"{y:.3f}", (max(1e-4, x), y), textcoords="offset points", xytext=(6, 4), fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(DOCS, "beta_sweep.png"), bbox_inches="tight")
plt.close()
print("wrote docs/beta_sweep.png")


# ---- Figure 3: sample reconstructions. Need to re-train seed 0 for the two networks.
GRID = 24
mask2d = mask.reshape(GRID, GRID)


def to_img(v):
    img = np.full(GRID * GRID, np.nan)
    img[mask] = v
    return img.reshape(GRID, GRID)


T_id = Tikhonov(J, "I"); T_no = Tikhonov(J, "NOSER")
lam_id = {s: base["tikhonov_I"]["lam_rel"][str(s)] for s in SNRS}
lam_no = {s: base["tikhonov_NOSER"]["lam_rel"][str(s)] for s in SNRS}

print("re-training seed 0 networks for sample figure (about 6 minutes)...")
net0 = ResMLP(208, Y.shape[1], width=256, n_blocks=4, seed=0)
net0.fit(dV[tr], Y[tr], J, beta=0.0, epochs=100, scale=scale, seed=0)
netC = ResMLP(208, Y.shape[1], width=256, n_blocks=4, seed=0)
netC.fit(dV[tr], Y[tr], J, beta=0.01, epochs=100, scale=scale, seed=0)

rng = np.random.default_rng(777)
pick = rng.choice(np.arange(te.start, te.stop), 4, replace=False)
for snr in (20, 40):
    fig, axes = plt.subplots(len(pick), 5, figsize=(10, 2.1 * len(pick)))
    titles = ["Ground truth", "Tikhonov (NOSER)", "Tikhonov (identity)",
              "Residual MLP", "ResMLP + consistency"]
    noise_rng = np.random.default_rng(1234 + snr)
    noisy = add_noise(dV[pick], snr, noise_rng)
    recos = [Y[pick], T_no.predict(noisy, lam_no[snr]), T_id.predict(noisy, lam_id[snr]),
             net0.predict(noisy, scale), netC.predict(noisy, scale)]
    vmax = max(0.6, float(np.nanmax(np.abs(Y[pick]))))
    for r in range(len(pick)):
        for c in range(5):
            ax = axes[r, c]
            ax.imshow(to_img(recos[c][r]), cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
            if c > 0:
                cc = np.corrcoef(recos[c][r], Y[pick][r])[0, 1]
                ax.set_xlabel(f"CC {cc:.2f}", fontsize=8)
    fig.suptitle(f"Sample reconstructions at SNR {snr} dB", y=1.0)
    plt.tight_layout()
    plt.savefig(fos.path.join(DOCS, "samples_snr{snr}.png"), bbox_inches="tight")
    plt.close()
    print(f"wrote docs/samples_snr{snr}.png")

# ---- Figure 4: same but for OOD (triangles / L-shapes) at 30 dB
pick = np.array([3, 10, 25, 42])
noise_rng = np.random.default_rng(4321 + 30)
noisy = add_noise(d["dV_ood"][pick], 30, noise_rng)
recos = [d["Y_ood"][pick], T_no.predict(noisy, lam_no[30]), T_id.predict(noisy, lam_id[30]),
         net0.predict(noisy, scale), netC.predict(noisy, scale)]
titles = ["Ground truth", "Tikhonov (NOSER)", "Tikhonov (identity)", "Residual MLP", "ResMLP + consistency"]
vmax = max(0.6, float(np.nanmax(np.abs(d["Y_ood"][pick]))))
fig, axes = plt.subplots(len(pick), 5, figsize=(10, 2.1 * len(pick)))
for r in range(len(pick)):
    for c in range(5):
        ax = axes[r, c]
        ax.imshow(to_img(recos[c][r]), cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(titles[c], fontsize=9)
        if c > 0:
            cc = np.corrcoef(recos[c][r], d["Y_ood"][pick][r])[0, 1]
            ax.set_xlabel(f"CC {cc:.2f}", fontsize=8)
fig.suptitle("Sample reconstructions on UNSEEN shapes at SNR 30 dB", y=1.0)
plt.tight_layout()
plt.savefig(os.path.join(DOCS, "samples_ood.png"), bbox_inches="tight")
plt.close()
print("wrote docs/samples_ood.png")
print("DONE")
