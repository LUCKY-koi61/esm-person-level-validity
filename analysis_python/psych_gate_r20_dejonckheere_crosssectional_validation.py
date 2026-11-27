#!/usr/bin/env python3
"""Cross-sectional external-criterion gate for the Dejonckheere ESM release.

This analysis deliberately does *not* treat baseline CES-D as a prospective
outcome. It tests a narrower question: in an independent 14-day ESM dataset,
do valence mean, variability, or within-day inertia show distinct associations
with a separately administered baseline depression scale? The source article
already studied related affect-dynamics questions, so this is a transparent
convergent-validation/replication check rather than a novel discovery.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
TS_FILE = ROOT / "data_raw" / "dejonckheere" / "0012_dejonckheere_ts.tsv"
STATIC_FILE = ROOT / "data_raw" / "dejonckheere" / "0012_dejonckheere_static.tsv"
RESULT_FILE = ROOT / "results" / "psych_gate_r20_dejonckheere_crosssectional_validation.json"
SEED = 20261113
N_BOOT = 3000


def valence_summary(rows: pd.DataFrame) -> tuple[float, float, float, int, int]:
    """Return mean, SD, within-day adjacent-beep inertia, and usable counts."""
    affect = rows[["day", "beep", "happy", "relaxed", "sad", "angry", "stressed"]].dropna().copy()
    affect["valence"] = (
        (affect["happy"] + affect["relaxed"]) / 2
        - (affect["sad"] + affect["angry"] + affect["stressed"]) / 3
    )
    affect = affect.sort_values(["day", "beep"])
    first, second = [], []
    for _, one_day in affect.groupby("day"):
        x = one_day["valence"].to_numpy(float)
        beep = one_day["beep"].to_numpy(int)
        adjacent = np.diff(beep) == 1
        first.extend(x[:-1][adjacent])
        second.extend(x[1:][adjacent])
    first, second = np.asarray(first), np.asarray(second)
    phi = np.nan
    if len(first) >= 5 and np.std(first) > 0 and np.std(second) > 0:
        phi = float(np.corrcoef(first, second)[0, 1])
    return (
        float(affect["valence"].mean()),
        float(affect["valence"].std(ddof=1)),
        phi,
        int(len(affect)),
        int(len(first)),
    )


def summaries(ts: pd.DataFrame, day_filter=None) -> pd.DataFrame:
    records = []
    for pid, person in ts.groupby("id"):
        if day_filter is not None:
            person = person.loc[day_filter(person["day"])]
        mean, sd, inertia, n_obs, n_pairs = valence_summary(person)
        records.append(
            {
                "id": int(pid),
                "mean_valence": mean,
                "sd_valence": sd,
                "inertia_valence": inertia,
                "n_observations": n_obs,
                "n_adjacent_pairs": n_pairs,
            }
        )
    return pd.DataFrame(records)


def percentile(x: list[float]) -> list[float]:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def repeatability(full: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame, rng) -> dict:
    merged = first.merge(second, on="id", suffixes=("_first", "_second"))
    out = {}
    for parameter in ("mean_valence", "sd_valence", "inertia_valence"):
        x = merged[f"{parameter}_first"].to_numpy(float)
        y = merged[f"{parameter}_second"].to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        values = []
        for _ in range(N_BOOT):
            take = rng.integers(0, len(x), len(x))
            values.append(float(np.corrcoef(x[take], y[take])[0, 1]))
        out[parameter] = {
            "n": int(len(x)),
            "half_window_pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "bootstrap_interval": percentile(values),
            "median_usable_observations_full_series": float(full["n_observations"].median()),
        }
    return out


def construct_validity(analysis: pd.DataFrame, rng) -> dict:
    outcome = analysis["ces_dmean"].to_numpy(float)
    specs = {
        "mean": ["mean_valence"],
        "mean_sd": ["mean_valence", "sd_valence"],
        "mean_inertia": ["mean_valence", "inertia_valence"],
        "mean_sd_inertia": ["mean_valence", "sd_valence", "inertia_valence"],
    }
    apparent, oob_r2 = {}, {name: [] for name in specs}
    for name, cols in specs.items():
        x = analysis[cols].to_numpy(float)
        apparent[name] = float(LinearRegression().fit(x, outcome).score(x, outcome))
    for _ in range(N_BOOT):
        take = rng.integers(0, len(analysis), len(analysis))
        in_bag = np.zeros(len(analysis), dtype=bool)
        in_bag[take] = True
        oob = np.flatnonzero(~in_bag)
        if len(oob) < 10:
            continue
        train_y, test_y = outcome[take], outcome[oob]
        for name, cols in specs.items():
            train_x = analysis.iloc[take][cols].to_numpy(float)
            test_x = analysis.iloc[oob][cols].to_numpy(float)
            model = LinearRegression().fit(train_x, train_y)
            oob_r2[name].append(float(model.score(test_x, test_y)))
    correlations = {}
    for col in ("mean_valence", "sd_valence", "inertia_valence"):
        values = []
        x = analysis[col].to_numpy(float)
        for _ in range(N_BOOT):
            take = rng.integers(0, len(analysis), len(analysis))
            values.append(float(np.corrcoef(x[take], outcome[take])[0, 1]))
        correlations[col] = {
            "pearson_r": float(np.corrcoef(x, outcome)[0, 1]),
            "bootstrap_interval": percentile(values),
        }
    models = {
        name: {
            "apparent_r2": apparent[name],
            "out_of_bag_r2_median": float(np.median(values)),
            "out_of_bag_r2_interval": percentile(values),
        }
        for name, values in oob_r2.items()
    }
    for name in ("mean_sd", "mean_inertia", "mean_sd_inertia"):
        delta = np.asarray(oob_r2[name]) - np.asarray(oob_r2["mean"])
        models[name]["out_of_bag_delta_r2_vs_mean"] = {
            "apparent": apparent[name] - apparent["mean"],
            "median": float(np.median(delta)),
            "bootstrap_interval": percentile(delta.tolist()),
        }
    return {"correlations": correlations, "models": models}


def main() -> None:
    ts = pd.read_csv(TS_FILE, sep="\t").sort_values(["id", "day", "beep"])
    static = pd.read_csv(STATIC_FILE, sep="\t")[["id", "ces_dmean"]]
    full = summaries(ts)
    first = summaries(ts, lambda day: day <= 7)
    second = summaries(ts, lambda day: day >= 8)
    analysis = full.merge(static, on="id").dropna().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    output = {
        "design": {
            "source": "Dejonckheere et al. 2019 / openESM 0012_dejonckheere",
            "esm_design": "14 days, 7 prompts per day; analysis retains observed complete affect records",
            "criterion": "baseline CES-D mean-item score (cross-sectional external scale, not a prospective outcome)",
            "valence_definition": "mean(happy, relaxed) - mean(sad, angry, stressed)",
            "inertia_definition": "Pearson correlation of valence at adjacent scheduled beeps within a calendar day; overnight pairs excluded",
            "bootstrap": f"{N_BOOT} participant bootstrap resamples",
            "boundary": "convergent validation/replication only; source article already addressed related affect dynamics and depressive symptoms",
        },
        "cohort": {
            "n": int(len(analysis)),
            "usable_observations": {
                "median": float(analysis.n_observations.median()),
                "range": [int(analysis.n_observations.min()), int(analysis.n_observations.max())],
            },
            "adjacent_within_day_pairs": {
                "median": float(analysis.n_adjacent_pairs.median()),
                "range": [int(analysis.n_adjacent_pairs.min()), int(analysis.n_adjacent_pairs.max())],
            },
        },
        "repeatability": repeatability(full, first, second, rng),
        "cross_sectional_construct_validity": construct_validity(analysis, rng),
    }
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"saved: {RESULT_FILE}")
    print("repeatability")
    for name, result in output["repeatability"].items():
        print(name, f"r={result['half_window_pearson_r']:.3f}", result["bootstrap_interval"])
    print("criterion associations")
    for name, result in output["cross_sectional_construct_validity"]["correlations"].items():
        print(name, f"r={result['pearson_r']:.3f}", result["bootstrap_interval"])
    for name, result in output["cross_sectional_construct_validity"]["models"].items():
        print(name, f"apparent R2={result['apparent_r2']:.3f}", result.get("out_of_bag_delta_r2_vs_mean", {}))


if __name__ == "__main__":
    main()
