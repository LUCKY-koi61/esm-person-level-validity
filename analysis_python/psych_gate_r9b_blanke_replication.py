#!/usr/bin/env python3
"""R9b：第三套独立数据的复现检验（Blanke 2020 study 1）。

外审的核心质疑是"两版数据不是独立复现"。Sicorello 的预处理版与 openESM 整合版
是同一研究的两种处理。本脚本用同一估计器、同一参数定义，在 Blanke et al. (2020)
study 1（不同实验室、不同国家、不同日程、6 项情绪形容词而非单一效价题）上
重算：块间信度—长度曲线、全序列惯性分布。

数据：data/openesm/0059_blanke/Blanke2020_study1.sav
输出：results/psych_gate_r9b_blanke_replication.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psych_gate_r9_length_simulation import (  # noqa: E402
    N_BOOT, observed_curve, observed_summary,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SRC = ROOT / "data_raw" / "blanke" / "Blanke2020_study1.sav"

POS = ["M_zufr", "M_entsp", "M_Aff1"]          # satisfied, relaxed, general affect
NEG = ["M_nieder", "M_bekuem", "M_nerv"]       # down, distressed, nervous
LAB = {"does not apply at all": 1.0, "applies strongly": 5.0}


def tonum(s: pd.Series) -> pd.Series:
    def f(v):
        if isinstance(v, str):
            v = v.strip()
            if v in LAB:
                return LAB[v]
            try:
                return float(v)
            except ValueError:
                return np.nan
        return float(v) if pd.notna(v) else np.nan
    return s.map(f).astype(float)


def cronbach(df: pd.DataFrame) -> float:
    k = df.shape[1]
    v = df.var(ddof=1)
    tot = df.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - v.sum() / tot))


def main():
    raw = pd.read_spss(SRC)
    raw["pid"] = raw["ID_anonym"].astype(str)
    raw["ts"] = pd.to_datetime(raw["A_time"], errors="coerce")

    items = pd.DataFrame({c: tonum(raw[c]) for c in POS + NEG})
    # orient all items so that higher = better mood
    for c in NEG:
        items[c] = 5.0 - items[c]
    alpha = cronbach(items.dropna())

    comp = items.mean(axis=1, skipna=True)
    n_items = items.notna().sum(axis=1)
    comp = comp.where(n_items >= 4)          # need >=4 of 6 items

    base = raw[["pid", "ts"]].copy()
    base["x_comp"] = comp
    base["x_single"] = tonum(raw["M_Aff1"])   # closest analogue to Sicorello's single item

    out = {"source": str(SRC.relative_to(ROOT)),
           "n_rows": int(len(raw)), "n_persons": int(raw["pid"].nunique()),
           "composite": "mean of 6 mood items, negatives reversed, >=4 items",
           "cronbach_alpha": alpha}

    for key, col in (("composite", "x_comp"), ("single_item", "x_single")):
        d = base[["pid", "ts", col]].dropna().rename(columns={col: "x"})
        d = d.sort_values(["pid", "ts"])
        out[f"{key}_summary"] = observed_summary(d)
        out[f"{key}_curve"] = observed_curve(d, n_boot=N_BOOT)

    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "psych_gate_r9b_blanke_replication.json"
    with open(f, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print(f"rows={out['n_rows']} persons={out['n_persons']} alpha={alpha:.2f}")
    for key in ("composite", "single_item"):
        s = out[f"{key}_summary"]
        print(f"\n{key}: full-series inertia n={s['n']} mean={s['mean']:.3f} "
              f"sd={s['sd']:.3f}")
        for L, v in out[f"{key}_curve"].items():
            print(f"  L={L:>3}: ICC={v['icc']:.2f} "
                  f"[{v['ci'][0]:.2f},{v['ci'][1]:.2f}] "
                  f"persons={v['n_valid_persons']} blocks={v['median_blocks']:.0f}")
    print("\nsaved:", f)


if __name__ == "__main__":
    main()
