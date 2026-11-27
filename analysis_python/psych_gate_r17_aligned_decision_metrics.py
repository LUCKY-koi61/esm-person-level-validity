#!/usr/bin/env python3
"""P0 alignment audit for the ESM transportability manuscript.

This script separates three quantities that must not share one length label:

1. agreement and top-q capture between two *half windows* of L observations;
2. the Spearman--Brown projection of their Pearson agreement to 2L observations;
3. in simulation, capture of the known true person parameter by one L-observation
   window, alongside agreement capture between two L-observation windows.

It also reports capture at q = 5%, 10%, 20%, and 25%, because a top-decile
selection is an application choice rather than an intrinsic property of an ESM
parameter.  This is an audit/reporting analysis, not a new estimator.

Output: results/psych_gate_r17_aligned_decision_metrics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import multivariate_normal, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psych_gate_r9_length_simulation import inertia_of, make_times  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
QS = (0.05, 0.10, 0.20, 0.25)
N_BOOT = 2_000
N_PERSONS = 400
REPS = 100
LENGTHS = (10, 20, 30, 45, 60, 90, 135, 175)
DROP = 0.25
PHI_MEAN = 0.22
PHI_SD = 0.17
ERROR_SD = 0.30
SEED = 20261113


def sb(r: float) -> float:
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > -1 else np.nan


def capture(a: np.ndarray, b: np.ndarray, q: float) -> float:
    k = max(1, int(round(q * len(a))))
    ia = set(np.argsort(-a)[:k])
    ib = set(np.argsort(-b)[:k])
    return float(len(ia & ib) / k)


def normal_benchmark(rho_s: float, q: float) -> float:
    """Expected top-q recall for a bivariate normal distribution."""
    r = float(2 * np.sin(np.pi * np.clip(rho_s, -0.999, 0.999) / 6))
    z = float(norm.ppf(1 - q))
    p_below = float(multivariate_normal(cov=[[1, r], [r, 1]]).cdf([z, z]))
    return float((2 * q - 1 + p_below) / q)


def parameter_vector(g: pd.DataFrame) -> dict[str, float]:
    x = g["x"].to_numpy(float)
    ev = g["event"].to_numpy(float)
    ts = g["ts"].to_numpy()
    react = np.nan
    if 0 < ev.sum() < len(ev) and np.std(x) > 1e-10:
        react = float(np.corrcoef(x, ev)[0, 1])
    return {
        "mean_affect": float(np.mean(x)),
        "affect_sd": float(np.std(x, ddof=1)),
        "event_rate": float(np.mean(ev)),
        "event_reactivity": react,
        "inertia": inertia_of(ts, x),
    }


def load_sicorello(which: str) -> pd.DataFrame:
    if which == "preprocessed":
        p = ROOT / "data_raw" / "sicorello" / "sders_pre.csv"
        d = pd.read_csv(p, low_memory=False)
        d["ts"] = pd.to_datetime(d["COMPLETED_TS"], errors="coerce")
        d = d.dropna(subset=["ts", "AFFECT_ESM_X", "NE.EVENT"]).rename(
            columns={"AFFECT_ESM_X": "x", "NE.EVENT": "event_raw",
                     "PARTICIPANT_ID": "pid"})
    elif which == "harmonized":
        p = ROOT / "data_raw" / "sicorello" / "0073_sicorello_ts.tsv"
        d = pd.read_csv(p, sep="\t", low_memory=False)
        d["ts"] = pd.to_datetime(d["completed"], errors="coerce")
        d = d.dropna(subset=["ts", "affect_grid_x", "negative_event"]).rename(
            columns={"affect_grid_x": "x", "negative_event": "event_raw", "id": "pid"})
    else:
        raise ValueError(which)
    d["pid"] = d["pid"].astype(str)
    d["event"] = (d["event_raw"] > 1).astype(float)
    return d.sort_values(["pid", "ts"])


def observed_day_halves(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Two calendar-day halves; metrics are explicitly for half windows."""
    rows, n1, n2 = [], [], []
    for _, g in df.groupby("pid"):
        g = g.sort_values("ts").reset_index(drop=True)
        days = np.sort(g["ts"].dt.date.unique())
        if len(days) < 4 or len(g) < 20:
            continue
        split = len(days) // 2
        first_days = set(days[:split])
        m = g["ts"].dt.date.isin(first_days).to_numpy()
        a, b = parameter_vector(g[m]), parameter_vector(g[~m])
        # Retain a common series only where inertia is estimable, matching the
        # manuscript's day-split analysis.
        if not (np.isfinite(a["inertia"]) and np.isfinite(b["inertia"])):
            continue
        rows.append((a, b)); n1.append(int(m.sum())); n2.append(int((~m).sum()))

    left = pd.DataFrame([x[0] for x in rows])
    right = pd.DataFrame([x[1] for x in rows])
    rng = np.random.default_rng(SEED)
    out = {
        "n_common_persons": int(len(left)),
        "median_occasions_per_half_window": float(np.median(np.r_[n1, n2])),
        "median_total_occasions": float(np.median(np.asarray(n1) + np.asarray(n2))),
        "parameters": {},
    }
    for p in left.columns:
        d = pd.DataFrame({"a": left[p], "b": right[p]}).dropna()
        a, b = d["a"].to_numpy(), d["b"].to_numpy()
        pearson = float(stats.pearsonr(a, b).statistic)
        rho = float(stats.spearmanr(a, b).statistic)
        boot = {str(q): [] for q in QS}
        for _ in range(n_boot):
            ix = rng.integers(0, len(a), len(a))
            for q in QS:
                boot[str(q)].append(capture(a[ix], b[ix], q))
        captures = {}
        for q in QS:
            vals = np.asarray(boot[str(q)])
            captures[str(q)] = {
                "capture": capture(a, b, q),
                "ci": [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))],
                "normal_benchmark": normal_benchmark(rho, q),
            }
        out["parameters"][p] = {
            "n": int(len(d)),
            "half_window_pearson_agreement": pearson,
            "half_window_spearman_rank_fidelity": rho,
            "projected_reliability_at_median_total_length": sb(pearson),
            "capture_between_half_windows": captures,
        }
    return out


def estimate_windows(rng: np.random.Generator, phi: np.ndarray, length: int,
                     dgp: str) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized window estimator for all simulated people.

    It retains the manuscript estimator: Pearson lag-1 correlation using only
    adjacent retained reports within 0.1--4 h and at least five valid pairs.
    """
    n = len(phi)
    ts = make_times(rng, length)
    if dgp == "drift":
        u = np.empty((length, n))
        u[0] = rng.normal(scale=.10, size=n)
        innov = .10 * np.sqrt(1 - .95 ** 2)
        for t in range(1, length):
            u[t] = .95 * u[t - 1] + rng.normal(scale=innov, size=n)
        phi_t = np.clip(phi[None, :] + u, -.85, .90)
        truth = phi_t.mean(axis=0)
    else:
        phi_t = np.broadcast_to(phi, (length, n))
        truth = phi.copy()

    x = np.empty((length, n))
    x[0] = rng.normal(size=n)
    innovation = rng.normal(size=(length, n))
    for t in range(1, length):
        p = phi_t[t]
        x[t] = p * x[t - 1] + np.sqrt(np.maximum(1 - p * p, 1e-3)) * innovation[t]
    if dgp == "heterogeneous_error":
        error = ERROR_SD * np.exp(rng.normal(0, .50, size=n))
        x = x + rng.normal(size=x.shape) * error[None, :]

    if dgp == "nonrandom_missing":
        keep_p = np.clip(.75 - .08 * (phi - PHI_MEAN) / PHI_SD, .35, .95)
    else:
        keep_p = np.full(n, 1 - DROP)
    keep = rng.random((length, n)) < keep_p[None, :]
    gaps = np.diff(ts).astype("timedelta64[s]").astype(float) / 3600.0
    usable = ((gaps > .1) & (gaps <= 4))[:, None] & keep[:-1] & keep[1:]
    w = usable.astype(float)
    a, b = x[:-1], x[1:]
    m = w.sum(axis=0)
    sa, sb = (a * w).sum(axis=0), (b * w).sum(axis=0)
    saa, sbb = (a * a * w).sum(axis=0), (b * b * w).sum(axis=0)
    sab = (a * b * w).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        va = saa - sa * sa / m
        vb = sbb - sb * sb / m
        cov = sab - sa * sb / m
        est = cov / np.sqrt(va * vb)
    est[(m < 5) | (va <= 1e-12) | (vb <= 1e-12)] = np.nan
    return est, truth


def simulation_cell(rng: np.random.Generator, length: int, dgp: str) -> dict | None:
    phi = np.clip(rng.normal(PHI_MEAN, PHI_SD, size=N_PERSONS), -.70, .85)
    a, truth = estimate_windows(rng, phi, length, dgp)
    b, _ = estimate_windows(rng, phi, length, dgp)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(truth)
    if ok.sum() < 80:
        return None
    a, b, truth = a[ok], b[ok], truth[ok]
    vals = {
        "coverage": float(ok.mean()),
        "agreement_pearson": float(np.corrcoef(a, b)[0, 1]),
    }
    for q in QS:
        vals[f"agreement_capture_q{q:.2f}"] = capture(a, b, q)
        vals[f"truth_capture_q{q:.2f}"] = capture(a, truth, q)
    return vals


def simulation() -> dict:
    rng = np.random.default_rng(SEED + 1)
    out = {
        "n_persons_per_replicate": N_PERSONS,
        "replicates": REPS,
        "planned_lengths": list(LENGTHS),
        "selection_fractions": list(QS),
        "dropout": DROP,
        "true_phi_distribution": {"mean": PHI_MEAN, "sd": PHI_SD},
        "scenarios": {},
    }
    for dgp in ("normal", "heterogeneous_error", "nonrandom_missing", "drift"):
        scen = {}
        for length in LENGTHS:
            rows = [r for r in (simulation_cell(rng, length, dgp) for _ in range(REPS)) if r]
            metrics = {}
            for key in rows[0]:
                x = np.asarray([r[key] for r in rows])
                metrics[key] = {
                    "median": float(np.median(x)),
                    "interval": [float(np.quantile(x, .025)), float(np.quantile(x, .975))],
                }
            scen[str(length)] = {"valid_replicates": len(rows), "metrics": metrics}
        out["scenarios"][dgp] = scen
    return out


def main() -> None:
    output = {
        "interpretation": {
            "half_window": "Agreement and capture compare two independent calendar-day half windows.",
            "projected_full_length": "Spearman--Brown projection is a reliability estimate for the median total series length, not the length at which capture was observed.",
            "truth_capture": "Available only in simulation because the true person parameter is not observed in the ESM data.",
        },
        "observed": {which: observed_day_halves(load_sicorello(which))
                     for which in ("preprocessed", "harmonized")},
        "simulation": simulation(),
    }
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / "psych_gate_r17_aligned_decision_metrics.json"
    with open(target, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("saved:", target)
    for source, x in output["observed"].items():
        print(f"{source}: n={x['n_common_persons']}, half={x['median_occasions_per_half_window']:.1f}, "
              f"total={x['median_total_occasions']:.1f}")
        for p, v in x["parameters"].items():
            c10 = v["capture_between_half_windows"]["0.1"]["capture"]
            print(f"  {p:16s} rho={v['half_window_spearman_rank_fidelity']:.2f} "
                  f"capture10={c10:.2f} SB(total)={v['projected_reliability_at_median_total_length']:.2f}")


if __name__ == "__main__":
    main()
