#!/usr/bin/env python3
"""门槛检验 R9（课题01 三改）：把"长度—信度"曲线重建为同一参数定义，并用
模拟检验外推。

外审指出的关键缺陷：R8b 的长度曲线用窗口内奇偶分割，估计的是 lag-2 自相关，
而主分析用的是 lag-1；两者混用后推出"约 80–90 次观测达到 .70"的外推结论。
本脚本：

  1. 观测数据：只用**互不重叠的连续块**、块内**同一 lag-1 定义**估计惯性；
     每人的多个块给出平行型信度（块间 ICC），并给出按人 bootstrap 的 CI。
  2. 模拟：生成与观测同构的 AR(1) 序列（人数、每日 beep 数、间隔、25% 随机
     缺失），套用**完全相同的估计器**，在若干"真实个体差异 σ_φ"与"单次评分
     误差"设定下给出纯估计噪声的信度—长度曲线。
  3. 观测 vs 模拟：观测 ICC 低于同 σ_φ 下的名义曲线 → 差值可读作"块间真实
     变化"占方差的比例。
  4. 以模拟曲线给出设计规则（达到 .70/.80 所需长度），并明确标注为模拟外推。

输出 results/psych_gate_r9_length_simulation.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CAP_H = 4.0
MIN_PAIRS = 5
LENGTHS = (6, 8, 10, 15, 20, 30, 40)
SIM_LENGTHS = (6, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200)
N_BOOT = 500
N_SIM_PERSONS = 400
SIM_REPS = 10
SEED = 20261105


# ---------------------------------------------------------------- estimator
def inertia_of(t, x, cap=CAP_H, min_pairs=MIN_PAIRS):
    """lag-1 autocorrelation over adjacent occasions 0.1 < gap <= cap."""
    if len(x) < min_pairs + 2:
        return np.nan
    gap = np.diff(t).astype("timedelta64[s]").astype(float) / 3600.0
    ok = (gap > 0.1) & (gap <= cap)
    if ok.sum() < min_pairs:
        return np.nan
    a, b = x[:-1][ok], x[1:][ok]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def block_inertias(t, x, L, cap=CAP_H, min_pairs=MIN_PAIRS):
    """All non-overlapping blocks of length L that yield a valid lag-1 estimate.

    Vectorised via prefix sums over the valid adjacent pairs (same estimator as
    inertia_of, i.e. Pearson r between occasion t and t+1 within the block).
    """
    n = len(x)
    if n < 2:
        return []
    gap = np.diff(t).astype("timedelta64[s]").astype(float) / 3600.0
    ok = ((gap > 0.1) & (gap <= cap)).astype(float)
    a, b = x[:-1], x[1:]
    P = np.empty((n - 1, 6))
    for j, v in enumerate((ok, a * ok, b * ok, a * a * ok,
                           b * b * ok, a * b * ok)):
        P[:, j] = np.cumsum(v)
    out = []
    for s in range(0, n - L + 1, L):
        lo, hi = s, s + L - 2
        if hi < lo:
            continue
        S = P[hi] - (P[lo - 1] if lo > 0 else 0.0)
        m = S[0]
        if m < min_pairs:
            continue
        saa = S[3] - S[1] ** 2 / m
        sbb = S[4] - S[2] ** 2 / m
        if saa <= 1e-12 or sbb <= 1e-12:
            continue
        cov = S[5] - S[1] * S[2] / m
        out.append(float(cov / np.sqrt(saa * sbb)))
    return out


def icc_1way(block_lists):
    """ICC(1,1) for unbalanced groups: one-way random effects."""
    vals, gids = [], []
    for i, bl in enumerate(block_lists):
        for v in bl:
            vals.append(v)
            gids.append(i)
    vals = np.asarray(vals, float)
    gids = np.asarray(gids, int)
    if len(vals) < 10:
        return np.nan, 0
    _, inv, cnt = np.unique(gids, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2
    vals, gids = vals[keep], gids[keep]
    if len(vals) < 10:
        return np.nan, 0
    _, inv = np.unique(gids, return_inverse=True)
    n_i = np.bincount(inv)
    ng = len(n_i)
    if ng < 10:
        return np.nan, int(ng)
    means = np.bincount(inv, weights=vals) / n_i
    gm = vals.mean()
    ss_b = float((n_i * (means - gm) ** 2).sum())
    ss_w = float(((vals - means[inv]) ** 2).sum())
    n_tot = len(vals)
    kbar = n_tot / ng
    k0 = kbar - float(np.var(n_i, ddof=1)) / (ng * kbar) if ng > 1 else kbar
    ms_b = ss_b / (ng - 1)
    ms_w = ss_w / (n_tot - ng)
    den = ms_b + (k0 - 1) * ms_w
    if den <= 0 or ms_w <= 0:
        return np.nan, int(ng)
    return float((ms_b - ms_w) / den), int(ng)


def observed_curve(df, lengths=LENGTHS, n_boot=N_BOOT, seed=SEED):
    """df: pid, ts (datetime64), x. Returns reliability per L with bootstrap CI."""
    rng = np.random.default_rng(seed)
    persons = [(pid, g.sort_values("ts")) for pid, g in df.groupby("pid")]
    out = {}
    for L in lengths:
        ests = []
        for _, g in persons:
            t = g["ts"].to_numpy()
            x = g["x"].to_numpy(float)
            if len(x) < 2 * L + 2:
                continue
            bl = block_inertias(t, x, L)
            if len(bl) >= 2:
                ests.append(bl)
        if len(ests) < 20:
            continue
        rel, n_used = icc_1way(ests)
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(ests), len(ests))
            r, _ = icc_1way([ests[i] for i in idx])
            if np.isfinite(r):
                boot.append(r)
        out[str(L)] = {
            "icc": rel, "n_persons": n_used, "n_valid_persons": len(ests),
            "median_blocks": float(np.median([len(b) for b in ests])),
            "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
                  if boot else [np.nan, np.nan],
        }
    return out


def observed_summary(df):
    """Per-person full-series inertia, for calibrating the simulation."""
    v = []
    for _, g in df.groupby("pid"):
        g = g.sort_values("ts")
        r = inertia_of(g["ts"].to_numpy(), g["x"].to_numpy(float))
        if np.isfinite(r):
            v.append(r)
    v = np.asarray(v)
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "q25": float(np.quantile(v, .25)), "q75": float(np.quantile(v, .75))}


# ---------------------------------------------------------------- simulation
def make_times(rng, n_beeps):
    """6 beeps/day, ~2h apart within day, 12h overnight."""
    ts = np.empty(n_beeps, dtype="datetime64[m]")
    cur = np.datetime64("2024-01-01T08:00")
    for i in range(n_beeps):
        if i > 0:
            step = (np.timedelta64(12, "h") if i % 6 == 0
                    else np.timedelta64(120 + int(rng.integers(-20, 21)), "m"))
            cur = cur + step
        ts[i] = cur
    return ts


def one_series(rng, ts_all, phi, obs_noise):
    n = len(ts_all)
    sd_eps = np.sqrt(max(1 - phi ** 2, 1e-3))
    e = rng.normal(scale=sd_eps, size=n)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    if obs_noise > 0:
        x = x + rng.normal(scale=obs_noise, size=n)
    keep = rng.random(n) > 0.25
    return ts_all[keep], x[keep]


def simulated_curve_repwise(lengths=SIM_LENGTHS, n=N_SIM_PERSONS, reps=SIM_REPS,
                            obs_noise=0.0, phi_mean=0.22, phi_sd=0.20, seed=SEED):
    """Median ICC across independent replicates, with 10-90% range."""
    rng = np.random.default_rng(seed)
    ts_all = make_times(rng, 6 * 80)
    rels = {str(L): [] for L in lengths}
    for _ in range(reps):
        store = {str(L): [] for L in lengths}
        for _ in range(n):
            phi = float(np.clip(rng.normal(phi_mean, phi_sd), -0.85, 0.9))
            ts, x = one_series(rng, ts_all, phi, obs_noise)
            for L in lengths:
                bl = block_inertias(ts, x, L)
                if len(bl) >= 2:
                    store[str(L)].append(bl)
        for L in lengths:
            r, _ = icc_1way(store[str(L)])
            if np.isfinite(r):
                rels[str(L)].append(r)
    out = {}
    for L in lengths:
        v = rels[str(L)]
        if v:
            out[str(L)] = {"icc": float(np.median(v)),
                           "q10": float(np.quantile(v, .1)),
                           "q90": float(np.quantile(v, .9)),
                           "reps": len(v)}
    return out


def design_rule(curve):
    """Smallest L with ICC >= threshold (linear interpolation)."""
    xs = np.array([float(k) for k in curve])
    ys = np.array([v["icc"] for v in curve.values()])
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    res = {}
    for thr in (0.6, 0.7, 0.8):
        if len(ys) == 0 or ys.max() < thr:
            res[str(thr)] = None
            continue
        i = int(np.argmax(ys >= thr))
        if i == 0:
            res[str(thr)] = float(xs[0])
            continue
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        res[str(thr)] = float(x0 + (thr - y0) * (x1 - x0) / (y1 - y0))
    return res


def extrapolate(curve):
    """Fit rel = n/(n+c) by least squares on the simulated points."""
    xs = np.array([float(k) for k in curve])
    ys = np.array([v["icc"] for v in curve.values()])
    ok = ys > 0.02
    xs, ys = xs[ok], ys[ok]
    # grid search is more robust than the closed form with noise
    grid = np.linspace(1, 2000, 20000)
    err = [(np.sum((xs / (xs + g) - ys) ** 2), g) for g in grid]
    c = min(err)[1]
    return {str(t): (float(t * c / (1 - t)) if t < 1 else None)
            for t in (0.7, 0.8)}, float(c)


def main():
    p = ROOT / "data_raw" / "sicorello" / "sders_pre.csv"
    d = pd.read_csv(p, low_memory=False)
    d["ts"] = pd.to_datetime(d["COMPLETED_TS"], errors="coerce")
    d = d.dropna(subset=["ts", "AFFECT_ESM_X"]).rename(
        columns={"AFFECT_ESM_X": "x", "PARTICIPANT_ID": "pid"})
    d["pid"] = d["pid"].astype(str)
    d = d.sort_values(["pid", "ts"])

    out = {"definition": "lag-1 AR, adjacent pairs 0.1-4h, min 5 pairs per block; "
                         "reliability = ICC(1,1) across all valid non-overlapping blocks",
           "cap_hours": CAP_H, "min_pairs": MIN_PAIRS,
           "observed_summary": observed_summary(d),
           "observed": observed_curve(d)}

    q = ROOT / "data_raw" / "sicorello" / "0073_sicorello_ts.tsv"
    h = pd.read_csv(q, sep="\t", low_memory=False)
    h["ts"] = pd.to_datetime(h["completed"], errors="coerce")
    h = h.dropna(subset=["ts", "affect_grid_x"]).rename(
        columns={"affect_grid_x": "x", "id": "pid"})
    h["pid"] = h["pid"].astype(str)
    h = h.sort_values(["pid", "ts"])
    out["observed_summary_harmonized"] = observed_summary(h)
    out["observed_harmonized"] = observed_curve(h, n_boot=N_BOOT // 2)

    for tag, noise in (("nominal", 0.0), ("rating_error", 0.55)):
        for sd in (0.12, 0.15, 0.20, 0.25):
            key = f"sim_{tag}_sd{sd:.2f}"
            out[key] = simulated_curve_repwise(obs_noise=noise, phi_sd=sd)
            out[f"design_rule_{key}"] = design_rule(out[key])
            out[f"extrapolation_{key}"] = extrapolate(out[key])

    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "psych_gate_r9_length_simulation.json"
    with open(f, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("observed full-series inertia:", out["observed_summary"])
    print("observed full-series inertia (harmonized):",
          out["observed_summary_harmonized"])
    print("\n=== observed block ICC (lag-1) ===")
    for L, v in out["observed"].items():
        print(f"  L={L:>3}: ICC={v['icc']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}] "
              f"persons={v['n_valid_persons']} blocks={v['median_blocks']:.0f}")
    print("=== observed, harmonized ===")
    for L, v in out["observed_harmonized"].items():
        print(f"  L={L:>3}: ICC={v['icc']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}] "
              f"persons={v['n_valid_persons']}")
    for key in sorted(k for k in out if k.startswith("sim_")):
        print(f"\n=== {key} ===")
        for L, v in out[key].items():
            print(f"  L={L:>3}: ICC={v['icc']:.2f} "
                  f"[{v['q10']:.2f},{v['q90']:.2f}]")
        print("  design rule:", out["design_rule_" + key])
        print("  extrapolated n for .70/.80:", out["extrapolation_" + key])
    print("\nsaved:", f)


if __name__ == "__main__":
    main()
