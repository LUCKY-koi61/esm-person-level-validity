#!/usr/bin/env Rscript

# Exploratory clinical-sample replication of person-ranking stability.
# Uses the pre-treatment ESM study period only from Geschwind et al. (2013)
# (residual-depression sample, 10 prompts/day). This is a reliability/ranking
# replication; it is not an outcome-validation or treatment-effect analysis.

options(stringsAsFactors = FALSE)
`%||%` <- function(x, y) if (is.null(x)) y else x

script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/02_geschwind_clinical_reliability_replication.R")
project_dir <- normalizePath(file.path(dirname(script_file), ".."), mustWork = FALSE)
data_file <- file.path(project_dir, "data_raw", "geschwind_2013", "0010_geschwind_ts.tsv")
result_dir <- file.path(project_dir, "results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)
stopifnot(file.exists(data_file))

raw <- read.delim(data_file, stringsAsFactors = FALSE)
required <- c("id", "day", "beep", "study_period", "sad")
stopifnot(all(required %in% names(raw)))

# Pre-treatment period, split into two non-overlapping three-day windows.
# In this release, completed observations in each study period occur on days 1--6.
d <- raw[
  raw$study_period == 0 & raw$day >= 1 & raw$day <= 6 & is.finite(raw$sad),
  required
]
d$window <- ifelse(d$day <= 3, "early", "late")

summarize_window <- function(x) {
  x <- x[order(x$day, x$beep), ]
  is_successive_within_day <- c(
    x$day[-1] == x$day[-nrow(x)] & x$beep[-1] == x$beep[-nrow(x)] + 1,
    FALSE
  )
  lag_index <- which(is_successive_within_day)
  usable_lag <- length(lag_index) >= 8L &&
    stats::sd(x$sad) > 0 &&
    stats::sd(x$sad[lag_index]) > 0 &&
    stats::sd(x$sad[lag_index + 1L]) > 0
  c(
    observations = nrow(x),
    lag_pairs = length(lag_index),
    sad_mean = mean(x$sad),
    sad_inertia = if (usable_lag) stats::cor(x$sad[lag_index], x$sad[lag_index + 1L]) else NA_real_
  )
}

window_list <- lapply(split(d, interaction(d$id, d$window, drop = TRUE)), summarize_window)
window_df <- data.frame(key = names(window_list), do.call(rbind, window_list), row.names = NULL)
key_parts <- do.call(rbind, strsplit(window_df$key, "\\."))
window_df$id <- as.integer(key_parts[, 1])
window_df$window <- key_parts[, 2]

early <- window_df[window_df$window == "early", c("id", "observations", "lag_pairs", "sad_mean", "sad_inertia")]
late <- window_df[window_df$window == "late", c("id", "observations", "lag_pairs", "sad_mean", "sad_inertia")]
names(early)[-1] <- paste0(names(early)[-1], "_early")
names(late)[-1] <- paste0(names(late)[-1], "_late")
analysis_data <- merge(early, late, by = "id")
analysis_data <- analysis_data[complete.cases(analysis_data), ]

eb_shrink_inertia <- function(x, lag_pairs) {
  # Sampling-error shrinkage sensitivity analysis.  Fisher-z sampling variance
  # is approximated as 1/(n_pairs - 3), and the population prior variance is
  # estimated by a DerSimonian-Laird moment estimator.  This is deliberately
  # not labelled a latent-variable or DSEM estimate.
  keep <- is.finite(x) & is.finite(lag_pairs) & lag_pairs > 3L
  z <- atanh(pmin(pmax(x[keep], -0.999999), 0.999999))
  s2 <- 1 / (lag_pairs[keep] - 3)
  w <- 1 / s2
  mu <- sum(w * z) / sum(w)
  q <- sum(w * (z - mu)^2)
  c_term <- sum(w) - sum(w^2) / sum(w)
  tau2 <- max(0, (q - (length(z) - 1)) / c_term)
  post_z <- if (tau2 <= 1e-12) {
    rep(mu, length(z))
  } else {
    (z / s2 + mu / tau2) / (1 / s2 + 1 / tau2)
  }
  out <- rep(NA_real_, length(x))
  out[keep] <- tanh(post_z)
  list(value = out, mu_fisher_z = mu, tau2_fisher_z = tau2)
}

metric_summary <- function(d, stem, estimator = c("raw", "eb_shrunk")) {
  estimator <- match.arg(estimator)
  early_var <- d[[paste0(stem, "_early")]]
  late_var <- d[[paste0(stem, "_late")]]
  if (estimator == "eb_shrunk") {
    early_var <- eb_shrink_inertia(early_var, d$lag_pairs_early)$value
    late_var <- eb_shrink_inertia(late_var, d$lag_pairs_late)$value
  }
  if (!all(is.finite(early_var)) || !all(is.finite(late_var)) ||
      stats::sd(early_var) == 0 || stats::sd(late_var) == 0) {
    return(c(rank_correlation = NA_real_, top_decile_recall = NA_real_))
  }
  rank_r <- stats::cor(early_var, late_var, method = "spearman")
  k <- ceiling(.10 * nrow(d))
  early_top <- d$id[order(-early_var, d$id)][seq_len(k)]
  late_top <- d$id[order(-late_var, d$id)][seq_len(k)]
  c(rank_correlation = rank_r, top_decile_recall = length(intersect(early_top, late_top)) / k)
}

mean_metrics <- stats::setNames(metric_summary(analysis_data, "sad_mean"), c("mean_rank_correlation", "mean_top_decile_recall"))
inertia_metrics <- stats::setNames(metric_summary(analysis_data, "sad_inertia"), c("inertia_rank_correlation", "inertia_top_decile_recall"))
inertia_eb_metrics <- stats::setNames(metric_summary(analysis_data, "sad_inertia", "eb_shrunk"), c("inertia_eb_rank_correlation", "inertia_eb_top_decile_recall"))
inertia_eb_early <- eb_shrink_inertia(analysis_data$sad_inertia_early, analysis_data$lag_pairs_early)
inertia_eb_late <- eb_shrink_inertia(analysis_data$sad_inertia_late, analysis_data$lag_pairs_late)
point <- c(
  analytic_participants = nrow(analysis_data),
  median_early_observations = stats::median(analysis_data$observations_early),
  median_late_observations = stats::median(analysis_data$observations_late),
  median_early_lag_pairs = stats::median(analysis_data$lag_pairs_early),
  median_late_lag_pairs = stats::median(analysis_data$lag_pairs_late),
  mean_metrics,
  inertia_metrics,
  inertia_eb_metrics,
  inertia_eb_early_tau2_fisher_z = inertia_eb_early$tau2_fisher_z,
  inertia_eb_late_tau2_fisher_z = inertia_eb_late$tau2_fisher_z
)

set.seed(20261122)
boot <- replicate(2000L, {
  x <- analysis_data[sample.int(nrow(analysis_data), nrow(analysis_data), replace = TRUE), ]
  # IDs are reindexed only for deterministic tie-breaking in a bootstrap draw.
  x$id <- seq_len(nrow(x))
  c(
    stats::setNames(metric_summary(x, "sad_mean"), c("mean_rank_correlation", "mean_top_decile_recall")),
    stats::setNames(metric_summary(x, "sad_inertia"), c("inertia_rank_correlation", "inertia_top_decile_recall")),
    stats::setNames(metric_summary(x, "sad_inertia", "eb_shrunk"), c("inertia_eb_rank_correlation", "inertia_eb_top_decile_recall"))
  )
})
boot <- t(boot)
ci <- t(apply(boot, 2, stats::quantile, probs = c(.025, .975), na.rm = TRUE, names = FALSE))

summary_out <- data.frame(
  metric = names(point), estimate = as.numeric(point),
  bootstrap_ci_low = NA_real_, bootstrap_ci_high = NA_real_, row.names = NULL
)
summary_out$bootstrap_ci_low[match(rownames(ci), summary_out$metric)] <- ci[, 1]
summary_out$bootstrap_ci_high[match(rownames(ci), summary_out$metric)] <- ci[, 2]
write.csv(summary_out, file.path(result_dir, "geschwind_clinical_reliability_replication_summary.csv"), row.names = FALSE)

report <- c(
  "# Geschwind clinical-sample reliability replication — exploratory result",
  "",
  "## Fixed analysis",
  "",
  "Only study period 0 (pre-treatment) is used. Days 1–3 and days 4–6 are non-overlapping windows. For momentary sadness, the analysis compares the person mean and same-day, adjacent-beep lag-1 autocorrelation. At least eight adjacent lag pairs and nonzero within-window variance are required. Stability is summarized as a Spearman rank correlation across windows and recall of the early top decile in the late top decile. This is a reliability/ranking analysis; it neither estimates an intervention effect nor predicts a diagnosis or functional endpoint.",
  "",
  "## Result",
  "",
  sprintf("Analytic n = %d. Sadness-mean rank stability: %.3f (participant-bootstrap 95%% CI %.3f to %.3f); early-top-decile recall: %.3f (95%% CI %.3f to %.3f). Sadness-inertia rank stability: %.3f (95%% CI %.3f to %.3f); early-top-decile recall: %.3f (95%% CI %.3f to %.3f).", point[["analytic_participants"]], point[["mean_rank_correlation"]], ci["mean_rank_correlation", 1], ci["mean_rank_correlation", 2], point[["mean_top_decile_recall"]], ci["mean_top_decile_recall", 1], ci["mean_top_decile_recall", 2], point[["inertia_rank_correlation"]], ci["inertia_rank_correlation", 1], ci["inertia_rank_correlation", 2], point[["inertia_top_decile_recall"]], ci["inertia_top_decile_recall", 1], ci["inertia_top_decile_recall", 2]),
  sprintf("A sampling-error shrinkage sensitivity analysis on the Fisher-z scale yielded inertia rank stability of %.3f (participant-bootstrap 95%% CI %.3f to %.3f) and early-top-decile recall of %.3f (95%% CI %.3f to %.3f). This sensitivity estimator partially pools short-series correlations; it is not a latent-variable or dynamic structural-equation estimate.", point[["inertia_eb_rank_correlation"]], ci["inertia_eb_rank_correlation", 1], ci["inertia_eb_rank_correlation", 2], point[["inertia_eb_top_decile_recall"]], ci["inertia_eb_top_decile_recall", 1], ci["inertia_eb_top_decile_recall", 2]),
  "",
  "## Decision boundary",
  "",
  "The sample is clinically relevant but the result remains an exploratory secondary analysis of an existing trial. It may strengthen the manuscript's generalizability claim about parameter-specific person ranking; it cannot clear the prospective external-outcome gate and must not be described as a treatment or clinical-prediction finding.",
  "",
  "Source: Geschwind et al. (2011), and openESM harmonized release 0010_geschwind (Zenodo 10.5281/zenodo.17347473)."
)
writeLines(report, file.path(result_dir, "geschwind_clinical_reliability_replication.md"))

message("Wrote results to: ", result_dir)
