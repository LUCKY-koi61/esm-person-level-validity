# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Forest plot: ranking stability → assets/figures/BarComparison/plot_comparison_Trajectory.py → param inherit
# (b) Forest plot: top-decile capture → assets/figures/BarComparison/plot_comparison_Trajectory.py → param inherit
# (c) Dot-and-interval plot: ΔOOF R² by sampling budget → assets/figures/LineTrend/plot_sweep.py → param inherit
# (d) Forest plot: paired budget differences → assets/figures/BarComparison/plot_comparison_Trajectory.py → param inherit
# Figure 3 is exported separately from the editable SVG in figures/.
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MM_TO_IN = 1 / 25.4


def require_columns(frame, columns, path):
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} contains non-finite values in {columns}")


def load_and_validate():
    ranking_path = RESULTS / "geschwind_paired_difference_inference.csv"
    budget_path = RESULTS / "fried_2022_common_cohort_budget_cv_summary.csv"
    draws_path = RESULTS / "fried_2022_common_cohort_budget_cv_draws.csv"
    ranking = pd.read_csv(ranking_path)
    budget = pd.read_csv(budget_path)
    draws = pd.read_csv(draws_path)
    require_columns(ranking, ["estimate", "bootstrap_ci_low", "bootstrap_ci_high"], ranking_path)
    require_columns(budget, ["nominal_prompt_budget", "median", "paired_q025", "paired_q975"], budget_path)
    require_columns(draws, ["nominal_prompt_budget", "mean_delta_oof_r2", "inertia_delta_oof_r2", "mean_minus_inertia_delta"], draws_path)
    if set(draws["nominal_prompt_budget"]) != {14, 21, 28}:
        raise ValueError("The common-cohort simulation must include exactly 14, 21, and 28 prompt budgets.")
    if draws.groupby("nominal_prompt_budget").size().nunique() != 1:
        raise ValueError("Each budget must contribute the same number of schedule/fold draws.")
    return ranking.set_index("metric"), budget, draws


def draw_interval(ax, point, lo, hi, y, color, marker="o"):
    ax.errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt=marker,
                color=color, markerfacecolor=color, markeredgecolor="white",
                markersize=6.5, capsize=2.2, elinewidth=1.25, zorder=3)


def add_panel_label(ax, label):
    ax.text(-0.17, 1.05, label, transform=ax.transAxes, fontweight="bold", fontsize=9,
            va="bottom", ha="left")


def create_ranking_figure(ranking):
    """Figure 1. All points are the reported statistic; whiskers are bootstrap 95% intervals."""
    labels = ["Sadness mean", "Raw lag-1 inertia", "Fisher-z partial pooling", "Hierarchical random slope"]
    rank_metrics = ["mean_rank", "raw_rank", "eb_rank", "hier_rank"]
    tail_metrics = ["mean_tail", "raw_tail", "eb_tail", "hier_tail"]
    colors = [CATEGORICAL[0], CATEGORICAL[3], CATEGORICAL[4], CATEGORICAL[5]]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM_TO_IN, 82 * MM_TO_IN), sharey=True,
                             gridspec_kw={"wspace": 0.35})
    for ax, metrics, title, xlabel, xmax in zip(
        axes,
        [rank_metrics, tail_metrics],
        ["Independent-window ranking stability", "Top-decile capture"],
        ["Spearman correlation across 3-day windows", "Proportion retained in later top decile"],
        [0.9, 0.95],
    ):
        for yi, metric, color in zip(y, metrics, colors):
            row = ranking.loc[metric]
            draw_interval(ax, row["estimate"], row["bootstrap_ci_low"], row["bootstrap_ci_high"], yi, color)
        ax.axvline(0, color="#D9D9D9", linewidth=0.7, linestyle="--", zorder=0)
        if title == "Top-decile capture":
            ax.axvline(0.10, color=GREY, linewidth=0.8, linestyle=":", zorder=0)
            ax.text(0.105, -0.43, "chance = .10", color="#666666", fontsize=6.5, va="center")
        ax.set_xlim(-0.10, xmax)
        ax.set_ylim(-0.62, len(labels) - 0.38)
        ax.set_yticks(y, labels)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.tick_params(axis="y", length=0)
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    fig.align_ylabels(axes)
    save_cns_figure(fig, FIGURES / "Fig1_person_ranking_stability")
    plt.close(fig)


def summary_from_all_draws(draws, value_column):
    """All 4,500 schedule/fold draws per budget enter every median and interval."""
    grouped = draws.groupby("nominal_prompt_budget", sort=True)[value_column]
    return grouped.agg(
        median="median",
        q025=lambda x: x.quantile(0.025),
        q975=lambda x: x.quantile(0.975),
    ).reset_index()


def paired_budget_differences(draws, value_column):
    """Within-schedule paired differences; every schedule/fold draw is retained."""
    wide = draws.pivot(index=["iteration", "cv_repeat"], columns="nominal_prompt_budget", values=value_column)
    labels = [(21, 14), (28, 14), (28, 21)]
    rows = []
    for high, low in labels:
        value = wide[high] - wide[low]
        rows.append({
            "contrast": f"{high} − {low}", "median": value.median(),
            "q025": value.quantile(.025), "q975": value.quantile(.975),
        })
    return pd.DataFrame(rows)


def create_budget_figure(draws):
    """Figure 2. Percentile ranges show paired schedule/fold variation, not population confidence intervals."""
    mean = summary_from_all_draws(draws, "mean_delta_oof_r2")
    inertia = summary_from_all_draws(draws, "inertia_delta_oof_r2")
    mean_budget_diff = paired_budget_differences(draws, "mean_delta_oof_r2")
    inertia_budget_diff = paired_budget_differences(draws, "inertia_delta_oof_r2")
    x = mean["nominal_prompt_budget"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM_TO_IN, 82 * MM_TO_IN), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    for frame, label, color, marker, offset in [
        (mean, "EMA mean added to baseline", CATEGORICAL[0], "o", -0.22),
        (inertia, "Lag-1 inertia added to mean", CATEGORICAL[3], "s", 0.22),
    ]:
        y = frame["median"].to_numpy(dtype=float)
        lo = frame["q025"].to_numpy(dtype=float)
        hi = frame["q975"].to_numpy(dtype=float)
        ax.errorbar(x + offset, y, yerr=[y - lo, hi - y], fmt=marker, color=color,
                    markerfacecolor=color, markeredgecolor="white", markersize=6.5,
                    capsize=2.4, elinewidth=1.2, label=label, zorder=3)
    ax.axhline(0, color=GREY, linewidth=0.7, linestyle="--", zorder=0)
    ax.set_xticks(x, ["14", "21", "28"])
    ax.set_xlabel("Scheduled prompts over the fixed 7-day horizon")
    ax.set_ylabel("Out-of-fold ΔR²")
    ax.set_title("Incremental prediction at each budget", loc="left", fontweight="bold", pad=29)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=2.2, borderaxespad=0, fontsize=7.5)
    ax.set_ylim(-0.16, 0.45)
    ax.annotate("a", (-0.17, 1), xycoords="axes fraction", xytext=(0, 28), textcoords="offset points", fontweight="bold", fontsize=9, ha="left", va="baseline")

    ax = axes[1]
    y = np.arange(3)[::-1]
    for frame, label, color, marker, offset in [
        (mean_budget_diff, "Change in mean increment", CATEGORICAL[0], "o", -0.13),
        (inertia_budget_diff, "Change in inertia increment", CATEGORICAL[3], "s", 0.13),
    ]:
        point = frame["median"].to_numpy(dtype=float)
        lo = frame["q025"].to_numpy(dtype=float)
        hi = frame["q975"].to_numpy(dtype=float)
        ax.errorbar(point, y + offset, xerr=[point - lo, hi - point], fmt=marker, color=color,
                    markerfacecolor=color, markeredgecolor="white", markersize=6.5,
                    capsize=2.4, elinewidth=1.2, label=label, zorder=3)
    ax.axvline(0, color=GREY, linewidth=0.7, linestyle="--", zorder=0)
    ax.set_yticks(y, mean_budget_diff["contrast"])
    ax.set_xlabel("Paired change in out-of-fold ΔR²")
    ax.set_title("Budget-to-budget sensitivity", loc="left", fontweight="bold", pad=29)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=2.2, borderaxespad=0, fontsize=7.5)
    ax.set_xlim(-0.16, 0.16)
    ax.annotate("b", (-0.17, 1), xycoords="axes fraction", xytext=(0, 28), textcoords="offset points", fontweight="bold", fontsize=9, ha="left", va="baseline")
    fig.text(0.5, -0.04,
             "Whiskers: 2.5th–97.5th percentiles across 150 prompt schedules × 30 repeated five-fold CV partitions.",
             ha="center", fontsize=6.5, color="#444444")
    save_cns_figure(fig, FIGURES / "Fig2_common_cohort_budget_utility")
    plt.close(fig)


def create_framework_figure():
    """Export Figure 3 from its editable vector source using librsvg."""
    source = FIGURES / "Fig3_assessment_evidence_framework.svg"
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("Install librsvg (rsvg-convert) to export Figure 3 from its SVG source.")
    subprocess.run(
        [converter, "--format", "pdf", "--output", str(source.with_suffix(".pdf")), str(source)],
        check=True,
    )
    subprocess.run(
        [converter, "--dpi-x", "600", "--dpi-y", "600", "--background-color", "white",
         "--output", str(source.with_suffix(".png")), str(source)],
        check=True,
    )


def write_statistics_report(ranking, budget, draws):
    report = f"""# Figure statistics and reproducibility report

## Figure 1: person-ranking stability

- **Source data:** `results/geschwind_paired_difference_inference.csv`, generated by `analysis/06_geschwind_paired_difference_inference.R` from Geschwind time-series data.
- **Participants:** 109 eligible participants, each contributing independent days 1–3 and days 4–6 windows.
- **Center statistic:** the observed split-window Spearman correlation or top-decile capture proportion.
- **Intervals:** participant-level bootstrap 95% percentile intervals (1,000 common resamples; 997–1,000 successful fits, depending on the statistic). The same participant draw was used for the mean and all three inertia estimators, enabling paired indicator contrasts.
- **Paired rank-stability contrasts:** mean minus raw inertia = {ranking.loc['mean_minus_raw_rank', 'estimate']:.3f} [{ranking.loc['mean_minus_raw_rank', 'bootstrap_ci_low']:.3f}, {ranking.loc['mean_minus_raw_rank', 'bootstrap_ci_high']:.3f}]; mean minus Fisher-z partial pooling = {ranking.loc['mean_minus_eb_rank', 'estimate']:.3f} [{ranking.loc['mean_minus_eb_rank', 'bootstrap_ci_low']:.3f}, {ranking.loc['mean_minus_eb_rank', 'bootstrap_ci_high']:.3f}]; mean minus hierarchical random slope = {ranking.loc['mean_minus_hier_rank', 'estimate']:.3f} [{ranking.loc['mean_minus_hier_rank', 'bootstrap_ci_low']:.3f}, {ranking.loc['mean_minus_hier_rank', 'bootstrap_ci_high']:.3f}].
- **Top-decile contrasts:** all point estimates favored the mean, but their paired bootstrap intervals included zero; the figure does not imply a decisive tail-capture difference.
- **Multiple-comparison correction:** none; these are prespecified descriptive sensitivity comparisons rather than a family of confirmatory null-hypothesis tests.

## Figure 2: schedule-specific common-cohort budget sensitivity

- **Source data:** all {len(draws):,} rows of `results/fried_2022_common_cohort_budget_cv_draws.csv`, generated by `analysis/05_fried_common_cohort_budget_comparison.R`.
- **Participants:** within each simulated schedule, the identical eligible participant pool was used at all prompt budgets. The schedule-specific common analytic set ranged from 39 to 51 participants (median *n* = {int(budget['common_n_median'].iloc[0])}); realized observation and lag-pair counts vary because of missed prompts.
- **Replicates:** 150 nested daily prompt schedules × 30 repeated participant-level five-fold cross-validation partitions × 3 budgets = {len(draws):,} rows.
- **Center statistic:** median out-of-fold incremental R² across those paired schedule/fold draws.
- **Whiskers:** 2.5th–97.5th percentiles of the paired schedule/fold distribution, conditional on the observed dataset. They are not population confidence intervals and are not hypothesis tests.
- **Prediction task:** exit DASS-21 depression from baseline DASS-21; first, add the EMA depression mean, then add lag-1 inertia.
- **No sampling-dose claim:** paired budget-to-budget percentile ranges for the mean and inertia increments overlapped zero. The analysis tests robustness of the mean-versus-inertia ordering under common cohort membership, not a causal effect of extra prompts.

## Figure 3: assessment-evidence framework

- **Status:** Conceptual synthesis of the manuscript’s assessment criteria. The branches refer to reported examples in Figures 1 and 2.
- **Purpose:** distinguishes computability from the two empirical requirements for a bounded person-level assessment claim: ranking stability and criterion performance.
- **Traceability:** The editable SVG links the ranking branch to Geschwind and the criterion branch to Fried. The two datasets illustrate different evidence requirements.
"""
    (FIGURES / "v1.2_figure_statistics_report.md").write_text(report, encoding="utf-8")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ranking, budget, draws = load_and_validate()
    create_ranking_figure(ranking)
    create_budget_figure(draws)
    create_framework_figure()
    write_statistics_report(ranking, budget, draws)


if __name__ == "__main__":
    main()
