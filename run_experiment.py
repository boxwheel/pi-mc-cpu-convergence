"""
Monte Carlo estimation of pi on CPU.

Compares three sampling strategies for estimating pi via the unit-disk / unit-square
hit-rate method (pi = 4 * (#hits / N)):

  1. plain   : i.i.d. uniform samples in [0,1)^2  (numpy PCG64)
  2. jittered: stratified jittered grid (m x m cells, one jittered point per cell)
  3. sobol   : scrambled Sobol quasi-random sequence (scipy.stats.qmc)

For each strategy we sweep N in {1e3 .. 1e7}, over SEEDS independent RNG seeds, and
record the absolute error |pi_hat - pi|. We then fit  error ~ c * N^(-k)  by a
log-log linear regression (log mean_abs_error ~ log(c) - k*log(N)) and report a 95%
CI for k from the OLS standard error of the slope.

Outputs (under artifacts/):
  convergence_full.csv  every (strategy,N,seed,pi_hat,abs_error)
  summary.csv           per (strategy,N): mean_abs_err, rmse, std, n_seeds, actual N
  fit.json              per-strategy c, k, k_CI95, R^2, n_points
  run.json              exact command, env, versions, seeds, N-list
  plot_loglog.png       combined log-log mean-abs-error vs N with fit lines
  plot_<strategy>.png   per-strategy log-log plot (for branch-node artifacts)
  csv_<strategy>.csv    per-strategy convergence summary (for branch-node artifacts)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats  # noqa: F401  (scipy version pin)
from scipy.optimize import curve_fit
from scipy.stats import qmc

PI_TRUE = float(np.pi)

# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------
def sample_plain(n: int, rng: np.random.Generator) -> np.ndarray:
    """N i.i.d. uniform points in [0,1)^2."""
    return rng.random((n, 2), dtype=np.float64)


def sample_jittered(n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Stratified jittered grid: m x m cells, one uniformly-jittered point per cell.

    Returns (points, actual_n). actual_n = m*m where m = round(sqrt(n)), chosen so
    the grid is square. Each point = cell_origin + uniform_jitter_in_cell.
    """
    m = max(1, int(round(math.sqrt(n))))
    # cell origins on the grid: (i+u)/m, (j+v)/m with u,v~U(0,1)
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    cells = np.stack([i.ravel(), j.ravel()], axis=1).astype(np.float64)
    jitter = rng.random(cells.shape, dtype=np.float64)
    pts = (cells + jitter) / m
    return pts, pts.shape[0]


def sample_sobol(n: int, seed: int) -> np.ndarray:
    """Scrambled Sobol quasi-random points in [0,1)^2 (a fresh scramble per seed)."""
    # scramble with a seed -> reproducible, distinct per seed
    sob = qmc.Sobol(d=2, scramble=True, seed=seed)
    # draw in power-of-two chunks then trim to n for a valid Sobol draw
    m = 1
    while m < n:
        m *= 2
    pts = sob.random(m)[:n]
    return pts


# ---------------------------------------------------------------------------
# pi estimator
# ---------------------------------------------------------------------------
def estimate_pi(pts: np.ndarray) -> float:
    hits = np.count_nonzero(np.sum(pts * pts, axis=1) <= 1.0)
    return 4.0 * hits / pts.shape[0]


# ---------------------------------------------------------------------------
# experiment driver
# ---------------------------------------------------------------------------
def run(strategy: str, n_list, seeds, base_seed: int) -> pd.DataFrame:
    rows = []
    for n in n_list:
        for s_idx, s in enumerate(seeds):
            rng_seed = (base_seed + s * 1009 + 7) & 0x7FFFFFFF
            rng = np.random.default_rng(rng_seed)
            if strategy == "plain":
                pts = sample_plain(n, rng)
                actual_n = pts.shape[0]
            elif strategy == "jittered":
                pts, actual_n = sample_jittered(n, rng)
            elif strategy == "sobol":
                pts = sample_sobol(n, seed=s)
                actual_n = pts.shape[0]
            else:
                raise ValueError(strategy)
            pi_hat = estimate_pi(pts)
            err = abs(pi_hat - PI_TRUE)
            rows.append(
                dict(strategy=strategy, N=int(n), actual_n=int(actual_n),
                     seed=int(s), rng_seed=int(rng_seed),
                     pi_hat=pi_hat, abs_error=err)
            )
    return pd.DataFrame(rows)


def fit_power_law(df: pd.DataFrame) -> dict:
    """Fit mean_abs_error ~ c * N^(-k) via log-log OLS on the per-N means.

    Uses actual_n as the x for jittered (so the stratified grid size is exact).
    Returns c, k, k_ci95 (slope 95% CI), r2, n_points, logN, logMeanErr arrays.
    """
    g = df.groupby("N" if "actual_n" not in df.columns else "actual_n")
    # use actual_n as x
    xkey = "actual_n"
    agg = df.groupby(xkey).agg(mean_err=("abs_error", "mean"),
                               rmse=("abs_error", lambda v: float(np.sqrt(np.mean(v**2)))),
                               std=("abs_error", "std"),
                               n_seeds=("abs_error", "size")).reset_index()
    x = np.asarray(agg[xkey], dtype=float)
    y = np.asarray(agg["mean_err"], dtype=float)
    logx, logy = np.log(x), np.log(y)
    n = len(x)
    # OLS: logy = a + b*logx  with b = -k
    slope, intercept, r, p_value, std_err = stats.linregress(logx, logy)
    k = -slope
    c = math.exp(intercept)
    # 95% CI for slope (t, df=n-2)
    tval = stats.t.ppf(0.975, df=n - 2)
    k_lo = -(slope + tval * std_err)
    k_hi = -(slope - tval * std_err)
    ss_res = np.sum((logy - (intercept + slope * logx)) ** 2)
    ss_tot = np.sum((logy - logy.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return dict(
        strategy=df["strategy"].iloc[0],
        c=c, k=k, k_ci95=[float(k_lo), float(k_hi)],
        slope=slope, intercept=intercept, r2=float(r2),
        p_value=float(p_value), slope_std_err=float(std_err),
        n_points=int(n), agg=agg.to_dict(orient="records"),
    )


def make_plot(df_all: pd.DataFrame, fits: dict, out: Path, title: str,
              strategies=None):
    strategies = strategies or list(df_all["strategy"].unique())
    colors = {"plain": "#1f77b4", "jittered": "#2ca02c", "sobol": "#d62728"}
    fig, ax = plt.subplots(figsize=(7.5, 5.3))
    for st in strategies:
        sub = df_all[df_all["strategy"] == st]
        agg = sub.groupby("actual_n").agg(
            m=("abs_error", "mean"), sd=("abs_error", "std")).reset_index()
        x = agg["actual_n"].to_numpy()
        ax.errorbar(x, agg["m"].to_numpy(), yerr=agg["sd"].to_numpy(),
                    fmt="o", ms=5, capsize=3, color=colors.get(st, "k"),
                    label=f"{st} (mean ± sd)")
        f = fits[st]
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, f["c"] * xs ** (-f["k"]), "--",
                color=colors.get(st, "k"),
                label=f"fit: k={f['k']:.3f}  (95% CI {f['k_ci95'][0]:.3f},{f['k_ci95'][1]:.3f})")
    # theoretical MC reference 1/sqrt(N)
    xmin, xmax = df_all["actual_n"].min(), df_all["actual_n"].max()
    xs = np.array([xmin, xmax])
    ax.plot(xs, 0.5 / np.sqrt(xs), ":", color="gray", lw=1, label=r"$0.5/\sqrt{N}$ (MC theory)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("N (samples)"); ax.set_ylabel("absolute error  |$\\hat\\pi$ - $\\pi$|")
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--n_min", type=int, default=1000)
    ap.add_argument("--n_max", type=int, default=10_000_000)
    ap.add_argument("--n_steps", type=int, default=9)
    ap.add_argument("--base_seed", type=int, default=20240630)
    ap.add_argument("--out", type=str, default="artifacts")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # geometric N ladder from n_min to n_max inclusive
    n_list = np.unique(
        np.round(np.logspace(np.log10(args.n_min), np.log10(args.n_max),
                             args.n_steps)).astype(int)
    )
    seeds = list(range(args.seeds))

    print(f"N ladder: {list(n_list)}", flush=True)
    print(f"seeds: {args.seeds}  base_seed={args.base_seed}", flush=True)

    strategies = ["plain", "jittered", "sobol"]
    frames = []
    fits = {}
    t0 = time.time()
    for st in strategies:
        ts = time.time()
        df = run(st, n_list, seeds, args.base_seed)
        df.to_csv(out / f"csv_{st}.csv", index=False)
        frames.append(df)
        f = fit_power_law(df)
        fits[st] = f
        print(f"[{st}] c={f['c']:.4g}  k={f['k']:.4f}  "
              f"k_CI95=({f['k_ci95'][0]:.4f},{f['k_ci95'][1]:.4f})  "
              f"R^2={f['r2']:.4f}  ({time.time()-ts:.1f}s)", flush=True)
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(out / "convergence_full.csv", index=False)

    # per-(strategy,N) summary
    summary = (df_all.groupby(["strategy", "actual_n"])
               .agg(mean_abs_err=("abs_error", "mean"),
                    rmse=("abs_error", lambda v: float(np.sqrt(np.mean(v**2)))),
                    std=("abs_error", "std"),
                    n_seeds=("abs_error", "size"),
                    mean_pi_hat=("pi_hat", "mean"))
               .reset_index().rename(columns={"actual_n": "N"})
               .sort_values(["strategy", "N"]))
    summary.to_csv(out / "summary.csv", index=False)

    # combined plot
    make_plot(df_all, fits, out / "plot_loglog.png",
              title=r"MC $\pi$ estimation: abs. error vs N (mean $\pm$ sd, "
                   f"{args.seeds} seeds)")
    # per-strategy plots
    for st in strategies:
        make_plot(df_all, fits, out / f"plot_{st}.png",
                  title=f"{st}: abs. error vs N (fit k={fits[st]['k']:.3f})",
                  strategies=[st])

    # fit.json
    with open(out / "fit.json", "w") as fh:
        json.dump(fits, fh, indent=2)

    # run.json
    run_meta = {
        "command": " ".join([sys.executable, "run_experiment.py"] + sys.argv[1:]),
        "argv": dict(vars(args)),
        "n_list": [int(x) for x in n_list],
        "seeds": seeds,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pi_true": PI_TRUE,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(out / "run.json", "w") as fh:
        json.dump(run_meta, fh, indent=2)

    # print a verdict
    winner = max(fits, key=lambda s: fits[s]["k"])
    print("\n=== VERDICT ===", flush=True)
    for st in strategies:
        print(f"  {st:9s}: k={fits[st]['k']:.4f}  c={fits[st]['c']:.4g}  "
              f"R^2={fits[st]['r2']:.4f}", flush=True)
    print(f"  fastest convergence: {winner}  (k={fits[winner]['k']:.4f})", flush=True)
    print(f"\nWrote artifacts to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
