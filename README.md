# pi-mc-cpu — Monte Carlo estimation of π on CPU

An empirical study of how three sampling strategies for Monte Carlo estimation of π
converge with sample count **N**, run entirely on a 4-vCPU CPU-only cloud sandbox
(no GPU). We estimate π via the unit-disk / unit-square hit-rate:

    π̂ = 4 · #{(x,y) : x² + y² ≤ 1} / N,    (x,y) ∈ [0,1)²

and measure **absolute error |π̂ − π|** vs N over many RNG seeds, then fit the
power law **error ≈ c · N^(−k)** by log-log OLS regression and report a 95 % CI
for the exponent **k**.

## Strategies

| tag | method | points per draw |
|-----|--------|-----------------|
| `plain`    | i.i.d. uniform, numpy PCG64 (`np.random.default_rng`)               | N |
| `jittered` | stratified jittered grid: m×m cells, one uniformly-jittered point per cell (m=round(√N)) | m² ≈ N |
| `sobol`    | scrambled Sobol quasi-random sequence (`scipy.stats.qmc.Sobol`, scramble=True)         | N (drawn to next power of 2, trimmed) |

## Results (25 seeds, N ∈ {1e3 … 1e7}, 9-point geometric ladder)

| strategy  | exponent **k** | 95 % CI for k       | prefactor **c** | R²     |
|-----------|---------------:|----------------------|----------------:|-------:|
| plain     | **0.469**      | (0.420, 0.517)       | 0.90            | 0.987  |
| sobol     | **0.734**      | (0.711, 0.757)       | 1.36            | 0.999  |
| jittered  | **0.762**      | (0.722, 0.803)       | 1.90            | 0.997  |

**Verdict.** All three beat chance, and the ranking by convergence speed is:

> **jittered (k≈0.76) ≳ sobol (k≈0.73) ≫ plain (k≈0.47).**

Plain MC's measured k≈0.47 reproduces the textbook N^(−1/2) rate. The two
variance-reduction strategies converge roughly **N^(−0.73..−0.76)** on this
problem — much faster than plain MC. Jittered is the point-estimate winner on the
disk-indicator, but its CI overlaps Sobol's, so on this integrand the two are
**statistically close**; both clearly dominate plain MC. (Sobol's theoretical
asymptotic rate is faster still, but the empirical exponent over this finite-N
range is ≈0.73, consistent with boundary/finite-N effects for the disk
indicator.)

## Reproduce

```bash
pip install --break-system-packages numpy scipy matplotlib pandas   # versions pinned in artifacts/run.json
python3 run_experiment.py --seeds 25 --n_min 1000 --n_max 10000000 --n_steps 9 --base_seed 20240630 --out artifacts
```

This is CPU-bound: ≈45 s on 4 vCPU. Outputs land in `artifacts/`:

- `convergence_full.csv` — every (strategy, N, seed, π̂, abs_error)
- `summary.csv` — per (strategy, N): mean abs error, RMSE, std, n_seeds
- `fit.json` — per-strategy c, k, k_CI95, R², regression stats
- `plot_loglog.png` — combined log-log mean-abs-error ± sd with fit lines + 1/√N reference
- `plot_<strategy>.png`, `csv_<strategy>.csv` — per-strategy views
- `run.json` — exact command, library versions, seeds, N-ladder, timing

## Files

- `run_experiment.py` — samplers, π estimator, log-log fit, plotting (single file, no other deps).
- `artifacts/` — the committed numerical evidence behind every claim above.

## Notes / honesty

- The disk indicator is discontinuous at the circle boundary, so the variance-reduction
  gains are real but more modest than for smooth integrands.
- Sobol points are drawn to the next power of two ≥ N then trimmed; trimming a (0,n)-net
  to a non-power-of-two slightly degrades the low-discrepancy property, which is standard
  practice and reflected in the measured k.
- All seeds and the full N-ladder are recorded in `run.json`; results are bit-reproducible.

This work is recorded in the Flywheel research graph (one branch per strategy,
merged into a single comparison/synthesis node). See the Flywheel node content for
the full reasoning trace and the attached convergence CSV + log-log plot artifacts.
