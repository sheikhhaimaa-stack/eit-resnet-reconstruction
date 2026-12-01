# Results (all numbers produced by the code in this folder)

Metric: image correlation CC (higher better) and relative image error RIE (lower better), averaged over test samples. Networks: mean +- std over 3 training seeds. Tikhonov baselines are deterministic (lambda tuned per SNR on validation).


## In-distribution test (circles/ellipses/rectangles)

| Method | CC @20 dB | CC @30 dB | CC @40 dB | CC @60 dB | RIE @20 dB | RIE @30 dB | RIE @40 dB | RIE @60 dB |
|---|---|---|---|---|---|---|---|---|
| Tikhonov (identity prior) | 0.692 | 0.733 | 0.750 | 0.757 | 0.730 | 0.691 | 0.682 | 0.679 |
| Tikhonov (NOSER prior) | 0.788 | 0.812 | 0.823 | 0.825 | 0.642 | 0.619 | 0.611 | 0.607 |
| ResMLP, beta=0 | 0.846±0.000 | 0.864±0.000 | 0.866±0.000 | 0.866±0.000 | 0.518±0.001 | 0.486±0.000 | 0.482±0.000 | 0.482±0.000 |
| ResMLP + consistency (beta=0.01, noisy V) | 0.827±0.003 | 0.847±0.002 | 0.850±0.002 | 0.850±0.002 | 0.550±0.004 | 0.515±0.003 | 0.510±0.003 | 0.510±0.003 |
| ResMLP + consistency (beta=0.01, CLEAN V, oracle) | 0.827±0.003 | 0.847±0.002 | 0.850±0.002 | 0.850±0.002 | 0.550±0.004 | 0.515±0.003 | 0.511±0.003 | 0.510±0.003 |

## Unseen shapes (triangles / L-shapes)

| Method | CC @20 dB | CC @30 dB | CC @40 dB | CC @60 dB | RIE @20 dB | RIE @30 dB | RIE @40 dB | RIE @60 dB |
|---|---|---|---|---|---|---|---|---|
| Tikhonov (identity prior) | 0.623 | 0.666 | 0.689 | 0.700 | 0.784 | 0.749 | 0.733 | 0.725 |
| Tikhonov (NOSER prior) | 0.714 | 0.743 | 0.762 | 0.764 | 0.713 | 0.687 | 0.671 | 0.667 |
| ResMLP, beta=0 | 0.773±0.000 | 0.790±0.000 | 0.792±0.000 | 0.792±0.000 | 0.619±0.001 | 0.596±0.000 | 0.593±0.000 | 0.593±0.000 |
| ResMLP + consistency (beta=0.01, noisy V) | 0.750±0.003 | 0.769±0.003 | 0.771±0.003 | 0.771±0.003 | 0.649±0.004 | 0.622±0.003 | 0.619±0.003 | 0.619±0.003 |
| ResMLP + consistency (beta=0.01, CLEAN V, oracle) | 0.750±0.003 | 0.769±0.003 | 0.771±0.003 | 0.771±0.003 | 0.649±0.004 | 0.622±0.004 | 0.619±0.003 | 0.619±0.003 |

## Does the consistency term help? (paired by seed, test CC difference = with - without)

| SNR | noisy-V consistency | clean-V (oracle) consistency |
|---|---|---|
| 20 dB | -0.0190 (per-seed: -0.0167, -0.0214, -0.0188) | -0.0190 (per-seed: -0.0168, -0.0213, -0.0189) |
| 30 dB | -0.0167 (per-seed: -0.0146, -0.0192, -0.0164) | -0.0168 (per-seed: -0.0146, -0.0193, -0.0164) |
| 40 dB | -0.0165 (per-seed: -0.0144, -0.0188, -0.0162) | -0.0165 (per-seed: -0.0144, -0.0188, -0.0163) |
| 60 dB | -0.0164 (per-seed: -0.0144, -0.0188, -0.0162) | -0.0165 (per-seed: -0.0144, -0.0188, -0.0163) |

## Beta selection (validation CC averaged over SNRs, seed 0)

- beta=0: 0.8602
- beta=0.01: 0.8447
- beta=0.1: 0.8172
- beta=1: 0.7698
