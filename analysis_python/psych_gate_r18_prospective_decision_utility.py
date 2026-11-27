#!/usr/bin/env python3
"""Prospective decision-utility gate using Kuczynski's 75-day diary study.

This is a validation analysis, not a clinical prediction model.  It asks whether
summary statistics from an early daily-depressed-mood window identify people
who have persistently high *later* depressed mood or loneliness.  The outcome
window (days 46--75) is separated from the predictor window (days 1--10,
1--20, or 1--30), so it is not a repeat-window ranking analysis.

The outcome is a future diary criterion, not a diagnosis or external clinical
endpoint.  Results therefore support a bounded claim about prospective diary
identification only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data_raw" / "kuczynski" / "0039_kuczynski_ts.tsv"
RESULTS = ROOT / "results"
SEED = 20261113
EARLY_LENGTHS = (10, 20, 30)
LATE_START, LATE_END = 46, 75
SELECTION_FRACTIONS = (0.10, 0.20, 0.25)
# Fifty fully repeated five-fold partitions provide uncertainty for this
# validation gate while keeping the complete multi-window analysis rerunnable.
N_REPEATS = 50
N_SPLITS = 5
MIN_CONSECUTIVE_PAIRS = 5
MIN_LATE_REPORTS = 20


def daily_data() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the documented 75-day design and average duplicate person-days."""
    raw = pd.read_csv(SOURCE, sep="\t", low_memory=False)
    source_rows = len(raw)
    extra_day_rows = int((raw["day"] > 75).sum())
    raw = raw[raw["day"].between(1, 75)].copy()
    cols = ["depressed", "anhedonia", "loneliness", "social_interaction"]
    daily = raw.groupby(["id", "day"], as_index=False)[cols].mean()
    audit = {
        "source_rows": int(source_rows),
        "rows_with_day_above_75_excluded": extra_day_rows,
        "rows_in_documented_day_range": int(len(raw)),
        "duplicate_person_day_rows_averaged": int(len(raw) - len(daily)),
        "analysis_person_days": int(len(daily)),
        "raw_identifiers": int(raw["id"].nunique()),
    }
    return daily.sort_values(["id", "day"]).reset_index(drop=True), audit


def inertia(days: np.ndarray, values: np.ndarray) -> float:
    """Pearson lag-1 correlation across adjacent observed calendar days."""
    consecutive = np.diff(days) == 1
    if consecutive.sum() < MIN_CONSECUTIVE_PAIRS:
        return np.nan
    a, b = values[:-1][consecutive], values[1:][consecutive]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def prospective_cohort(daily: pd.DataFrame, length: int, outcome: str) -> pd.DataFrame:
    """Construct a common-window cohort for an early predictor and late outcome."""
    min_early = int(np.ceil(.60 * length))
    rows = []
    for pid, person in daily.groupby("id"):
        early = person[(person.day >= 1) & (person.day <= length)].dropna(subset=["depressed"])
        late = person[(person.day >= LATE_START) & (person.day <= LATE_END)].dropna(subset=[outcome])
        if len(early) < min_early or len(late) < MIN_LATE_REPORTS:
            continue
        x, day = early.depressed.to_numpy(float), early.day.to_numpy(float)
        phi = inertia(day, x)
        if not np.isfinite(phi):
            continue
        rows.append({
            "id": int(pid),
            "early_mean": float(x.mean()),
            "early_sd": float(x.std(ddof=1)),
            "early_inertia": phi,
            "n_early": int(len(early)),
            "n_late": int(len(late)),
            "late_mean": float(late[outcome].mean()),
        })
    return pd.DataFrame(rows)


def top_mask(values: np.ndarray, q: float) -> np.ndarray:
    """Exactly the upper q fraction, resolving ties deterministically by index."""
    k = max(1, int(round(q * len(values))))
    out = np.zeros(len(values), dtype=bool)
    out[np.argsort(-values, kind="mergesort")[:k]] = True
    return out


def capture(scores: np.ndarray, y: np.ndarray, q: float) -> float:
    selected = top_mask(scores, q)
    return float((selected & y).sum() / selected.sum())


def evaluate(cohort: pd.DataFrame, q: float) -> dict:
    """Repeated, participant-level CV with pooled out-of-fold decisions per repeat."""
    y = top_mask(cohort.late_mean.to_numpy(float), q).astype(int)
    specs = {
        "mean": ["early_mean"],
        "mean_sd": ["early_mean", "early_sd"],
        "mean_inertia": ["early_mean", "early_inertia"],
        "mean_sd_inertia": ["early_mean", "early_sd", "early_inertia"],
        "inertia": ["early_inertia"],
    }
    values = {name: {"auc": [], "capture": []} for name in specs}
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    # One prediction vector per model for each repeated five-fold partition.
    pred = {name: np.full(len(cohort), np.nan) for name in specs}
    current_repeat = 0
    for split_no, (train, test) in enumerate(splitter.split(cohort, y)):
        repeat = split_no // N_SPLITS
        if repeat != current_repeat:
            for name, scores in pred.items():
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"Incomplete out-of-fold predictions for {name}")
                values[name]["auc"].append(float(roc_auc_score(y, scores)))
                values[name]["capture"].append(capture(scores, y, q))
                pred[name] = np.full(len(cohort), np.nan)
            current_repeat = repeat
        for name, cols in specs.items():
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
            )
            x = cohort[cols].to_numpy(float)
            model.fit(x[train], y[train])
            pred[name][test] = model.predict_proba(x[test])[:, 1]
    for name, scores in pred.items():
        if not np.isfinite(scores).all():
            raise RuntimeError(f"Incomplete final out-of-fold predictions for {name}")
        values[name]["auc"].append(float(roc_auc_score(y, scores)))
        values[name]["capture"].append(capture(scores, y, q))

    summary = {}
    for name, metric in values.items():
        summary[name] = {
            key: {
                "median": float(np.median(x)),
                "interval": [float(np.quantile(x, .025)), float(np.quantile(x, .975))],
            }
            for key, x in metric.items()
        }
    for name in ("mean_sd", "mean_inertia", "mean_sd_inertia"):
        summary[name]["delta_auc_vs_mean"] = {
            "median": float(np.median(np.asarray(values[name]["auc"]) - np.asarray(values["mean"]["auc"]))),
            "interval": [
                float(np.quantile(np.asarray(values[name]["auc"]) - np.asarray(values["mean"]["auc"]), .025)),
                float(np.quantile(np.asarray(values[name]["auc"]) - np.asarray(values["mean"]["auc"]), .975)),
            ],
        }
    return {
        "n": int(len(cohort)),
        "cases": int(y.sum()),
        "selection_fraction": q,
        "chance_capture": q,
        "models": summary,
    }


def summarize_cohort(cohort: pd.DataFrame) -> dict:
    return {
        "n": int(len(cohort)),
        "early_reports": {
            "median": float(cohort.n_early.median()),
            "range": [int(cohort.n_early.min()), int(cohort.n_early.max())],
        },
        "late_reports": {
            "median": float(cohort.n_late.median()),
            "range": [int(cohort.n_late.min()), int(cohort.n_late.max())],
        },
        "predictor_outcome_correlations": {
            key: float(cohort[key].corr(cohort.late_mean))
            for key in ("early_mean", "early_sd", "early_inertia")
        },
    }


def main() -> None:
    d, source_audit = daily_data()
    output = {
        "design": {
            "source": "Kuczynski 2021/2022 75-day daily diary, openESM 0039",
            "predictor": "Early daily depressed-mood mean, SD, and adjacent-day inertia",
            "outcome": "Mean criterion in days 46-76; not a clinical endpoint",
            "early_lengths": list(EARLY_LENGTHS),
            "outcomes": ["depressed", "loneliness"],
            "selection_fractions": list(SELECTION_FRACTIONS),
            "cv": f"{N_REPEATS} repeated {N_SPLITS}-fold participant-level CV",
            "source_audit": source_audit,
        },
        "analyses": {},
    }
    for outcome in ("depressed", "loneliness"):
        output["analyses"][outcome] = {}
        for length in EARLY_LENGTHS:
            cohort = prospective_cohort(d, length, outcome)
            output["analyses"][outcome][str(length)] = {
                "cohort": summarize_cohort(cohort),
                "decision_metrics": {str(q): evaluate(cohort, q) for q in SELECTION_FRACTIONS},
            }
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / "psych_gate_r18_prospective_decision_utility.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print("saved:", target)
    for outcome, by_length in output["analyses"].items():
        print(outcome)
        for length, result in by_length.items():
            primary = result["decision_metrics"]["0.1"]
            mean = primary["models"]["mean"]
            inertia = primary["models"]["inertia"]
            inc = primary["models"]["mean_inertia"]["delta_auc_vs_mean"]
            print(
                f"  L={length}: n={primary['n']}, cases={primary['cases']}, "
                f"mean AUC={mean['auc']['median']:.3f}, capture={mean['capture']['median']:.3f}; "
                f"inertia AUC={inertia['auc']['median']:.3f}; "
                f"mean+inertia ΔAUC={inc['median']:.3f}"
            )


if __name__ == "__main__":
    main()
