"""Collect results/*.json into results.md and results.csv (mean +- std over seeds)."""
import json, glob, numpy as np
import os
from _paths import ROOT, DATA, RESULTS, LOGS, DOCS

SNRS = ("20", "30", "40", "60")
base = json.load(open(os.path.join(RESULTS, "baselines.json")))
beta = open(os.path.join(ROOT, "chosen_beta.txt")).read().split(":")[1].strip()
groups = {"ResMLP, beta=0": "b0_s*", f"ResMLP + consistency (beta={beta}, noisy V)": "bstar_s*",
          f"ResMLP + consistency (beta={beta}, CLEAN V, oracle)": "oracle_s*"}


def stat(files, split, s, key):
    v = np.array([json.load(open(f))[split][s][key] for f in files])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else float("nan"), len(v)


rows = []
for split, title in (("test", "In-distribution test (circles/ellipses/rectangles)"),
                     ("ood", "Unseen shapes (triangles / L-shapes)")):
    rows.append((title, split))
md = ["# Results (all numbers produced by the code in this folder)\n",
      "Metric: image correlation CC (higher better) and relative image error RIE (lower better), "
      "averaged over test samples. Networks: mean +- std over 3 training seeds. "
      "Tikhonov baselines are deterministic (lambda tuned per SNR on validation).\n"]
csv = ["split,method,snr_db,cc_mean,cc_std,rie_mean,rie_std,n_seeds"]
for title, split in rows:
    md.append(f"\n## {title}\n")
    md.append("| Method | " + " | ".join(f"CC @{s} dB" for s in SNRS) + " | " +
              " | ".join(f"RIE @{s} dB" for s in SNRS) + " |")
    md.append("|---|" + "---|" * 8)
    for name, key in (("Tikhonov (identity prior)", "tikhonov_I"), ("Tikhonov (NOSER prior)", "tikhonov_NOSER")):
        cc = [base[key][split][s]["cc"] for s in SNRS]
        rie = [base[key][split][s]["rie"] for s in SNRS]
        md.append(f"| {name} | " + " | ".join(f"{c:.3f}" for c in cc) + " | " +
                  " | ".join(f"{r:.3f}" for r in rie) + " |")
        for s, c, r in zip(SNRS, cc, rie):
            csv.append(f"{split},{name},{s},{c:.4f},,{r:.4f},,1")
    for name, pat in groups.items():
        files = sorted(glob.glob(os.path.join(RESULTS, f"{pat}.json")))
        ccs = [stat(files, split, s, "cc") for s in SNRS]
        ries = [stat(files, split, s, "rie") for s in SNRS]
        md.append(f"| {name} | " + " | ".join(f"{m:.3f}±{sd:.3f}" for m, sd, _ in ccs) + " | " +
                  " | ".join(f"{m:.3f}±{sd:.3f}" for m, sd, _ in ries) + " |")
        for s, (cm, cs, n), (rm, rs, _) in zip(SNRS, ccs, ries):
            csv.append(f"{split},{name},{s},{cm:.4f},{cs:.4f},{rm:.4f},{rs:.4f},{n}")

# paired difference: consistency term vs none, same seeds, in-distribution test
md.append("\n## Does the consistency term help? (paired by seed, test CC difference = with - without)\n")
md.append("| SNR | noisy-V consistency | clean-V (oracle) consistency |\n|---|---|---|")
for s in SNRS:
    cells = []
    for pat in ("bstar_s", "oracle_s"):
        diffs = [json.load(open(os.path.join(RESULTS, f"{pat}{i}.json")))["test"][s]["cc"] -
                 json.load(open(f"results/b0_s{i}.json"))["test"][s]["cc"] for i in range(3)]
        cells.append(f"{np.mean(diffs):+.4f} (per-seed: " + ", ".join(f"{x:+.4f}" for x in diffs) + ")")
    md.append(f"| {s} dB | {cells[0]} | {cells[1]} |")
md.append("\n## Beta selection (validation CC averaged over SNRs, seed 0)\n")
for b in ("0", "0.01", "0.1", "1"):
    r = json.load(open(os.path.join(RESULTS, f"b{b}_s0.json")))["val"]
    md.append(f"- beta={b}: {np.mean([r[s]['cc'] for s in SNRS]):.4f}")
open(os.path.join(ROOT, "results.md"), "w").write("\n".join(md) + "\n")
open(os.path.join(ROOT, "results.csv"), "w").write("\n".join(csv) + "\n")
print("\n".join(md))
