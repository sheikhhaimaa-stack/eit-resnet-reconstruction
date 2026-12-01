# Noise-robust EIT image reconstruction

A study of noise-robust reconstruction for 2-D Electrical Impedance Tomography (EIT):
classical **Tikhonov** baselines (identity and NOSER priors) versus a **residual neural network**,
with and without a **measurement-consistency** loss term.

The task is to recover a conductivity change image from boundary voltage measurements,
in the presence of Gaussian measurement noise. The problem is severely ill-posed, so even
small amounts of noise destroy naive reconstructions.

## Headline result

![CC vs SNR](docs/cc_vs_snr.png)

The residual network beats the best Tikhonov baseline by 0.04-0.06 image correlation at every
noise level, and the gap is preserved on unseen shapes (triangles, L-shapes) that it never saw
in training.

| Test image correlation | 20 dB | 30 dB | 40 dB | 60 dB |
|---|---|---|---|---|
| Tikhonov (identity prior) | 0.692 | 0.733 | 0.750 | 0.757 |
| Tikhonov (NOSER prior)    | 0.788 | 0.812 | 0.823 | 0.825 |
| Residual network          | **0.846** | **0.864** | **0.866** | **0.866** |
| Residual network + consistency (beta=0.01) | 0.827 | 0.847 | 0.850 | 0.850 |

Networks: mean over 3 training seeds (seed std around 0.0005).
Tikhonov lambda is tuned per SNR on a held-out validation split.

## Sample reconstructions (test set, 20 dB SNR)

![Samples at 20 dB](docs/samples_snr20.png)

Unseen shapes (triangles and L-shapes) at 30 dB:

![Unseen shapes](docs/samples_ood.png)

## The measurement-consistency loss did not help here

The idea: add a term that penalizes the reconstruction for disagreeing with the voltage
measurements through the linear forward model.

    L  =  mean (sigma_hat - sigma_true)^2  +  beta * mean (J sigma_hat - V)^2

![Beta sweep](docs/beta_sweep.png)

Validation image correlation drops monotonically as beta grows (0 > 0.01 > 0.1 > 1), and the
in-distribution test correlation drops by about 0.017 at the chosen beta=0.01, across every
seed and every SNR. Swapping noisy voltages for clean voltages in the term changes results
by only about 1e-4, so measurement noise is not the main cause. A plausible untested
explanation is model mismatch: the coarse-mesh linear Jacobian does not fully reproduce the
fine-mesh nonlinear data (the voltage-change norm ratio is 0.72-0.90 in `tests/test_fem.py`).

This result, while negative, is consistent with the published [PhyDNN paper (arXiv 2512.03512)](https://arxiv.org/abs/2512.03512),
which reports only a small gain (SSIM 0.9754 -> 0.9765) from the same loss structure on their
setup, and uses a learned forward surrogate rather than a fixed analytic J.

## Method

**Forward model.** 2-D FEM on the unit disk, 16 electrodes, point-electrode model,
adjacent drive / adjacent measurement (208 differential voltages per frame).
See `src/eit_fem.py`.

**Avoiding the inverse crime.** Simulation data is generated on a fine mesh
(6,144 triangles). The Jacobian used by all reconstruction methods lives on a
coarse mesh (640 triangles). `tests/test_fem.py` verifies that the Jacobian
matches finite differences (relative error 1.7e-4).

**Dataset.** 20,000 samples with 1-3 random circles, ellipses or rectangles
(contrast +/- 0.2 - 0.6). 2,000 additional samples with unseen shapes (triangles,
L-shapes) form the out-of-distribution test set.
Split: 16,000 train / 2,000 validation / 2,000 test.

**Noise model.** Per-sample SNR: noise std = rms(clean dV) / 10^(SNR/20), Gaussian.
Training draws SNR uniformly from 15-60 dB; fresh noise is drawn every epoch.
Test sets use fixed noise seeds that are identical for every method.

**Reconstruction methods.**
- Tikhonov with identity prior and with the NOSER diagonal prior. Lambda tuned per SNR
  on the validation split.
- Residual MLP: 4 residual blocks of width 256, output 400 pixels (24x24 disk mask).
  Hand-written numpy backprop; gradient checked numerically in `tests/test_grad.py`
  (worst relative error 1.6e-6).
- Trained with Adam, cosine learning-rate schedule, 100 epochs.

## Reproduce

Requires Python 3.10+ and only numpy / scipy / matplotlib (see `requirements.txt`).

```bash
pip install -r requirements.txt

# Sanity checks (~1 second)
python3 tests/test_fem.py
python3 tests/test_grad.py

# Generate the simulated dataset (~2.5 min on 2 cores, writes data.npz ~25 MB)
python3 src/make_data.py 20000 2000

# Classical baselines
python3 src/baselines.py

# Full experiment: 12 networks across 3 seeds and 4 beta values (~20 min on 2 cores)
./scripts/run_all.sh

# Aggregate into results.md / results.csv
python3 src/aggregate.py

# Regenerate figures (re-trains seed-0 networks, ~6 min)
python3 src/make_figures.py
```

All per-run numbers are kept as JSON in `results/`; per-epoch training logs are in `logs/`.

## Repository layout

```
src/            core code (FEM, models, data generation, training, aggregation, figures)
tests/          numerical sanity checks (FEM Jacobian vs finite differences, backprop gradients)
scripts/        experiment drivers (run_all.sh, hyperparameter tuning, exploration)
results/        per-run JSON results, aggregated tables (committed, so the paper tables reproduce without rerunning)
logs/           raw per-epoch training logs for every run (committed for the same reason)
docs/           generated figures used in this README
```

## Limitations

- **Simulation only.** No real measured phantom or clinical data. Adding one public
  phantom dataset is the clearest next step.
- **Fully connected residual network**, not convolutional. PyTorch was not available in
  the environment where the experiments were run.
- **Point electrode model** rather than the complete electrode model (CEM).
- **2-D only.** Full 3-D would need a larger mesh and training infrastructure.
- **Dataset-sampling variance is not captured** - all three seeds share one dataset,
  so the reported seed std is training variance only.
- **Hyperparameter search is light** - two architectures tried, coarse beta grid.
- **The loss form is not novel** - see the PhyDNN reference above.

## Possible next steps

- Convolutional ResNet / U-Net in PyTorch, with the same experimental protocol.
- Complete electrode model (CEM) and the Kyoto / KIT4 public phantom datasets.
- Finer beta sweep, especially beta < 0.01 where the consistency term might still help.
- Learned forward-model surrogate instead of the fixed analytic J, to see whether the
  consistency term helps once the forward operator better matches the data.

## License

MIT, see `LICENSE`.
