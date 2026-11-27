#!/usr/bin/env Rscript

# Exploratory external-scale validation in Fried et al. (2022).
# Design fixed before inspecting model output:
#   predictor window = days 1--7 of 14-day EMA (four scheduled prompts/day)
#   criterion        = exit DASS-21 depression score (retrospective later week)
#   comparators      = baseline DASS depression, then EMA mean, then EMA inertia
# This is a small open-data replication/feasibility study, not a preregistered
# confirmatory validation and not evidence for clinical screening.

options(stringsAsFactors = FALSE)

`%||%` <- function(x, y) if (is.null(x)) y else x

script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/01_fried_2022_external_validation.R")
project_dir <- normalizePath(file.path(dirname(script_file), ".."), mustWork = FALSE)
data_dir <- file.path(project_dir, "data_raw", "fried_2022")
result_dir <- file.path(project_dir, "results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

ema_file <- file.path(data_dir, "clean_ema.csv")
survey_file <- file.path(data_dir, "clean_prepost.csv")
stopifnot(file.exists(ema_file), file.exists(survey_file))

ema <- read.csv(ema_file, stringsAsFactors = FALSE)
survey <- read.csv(survey_file, stringsAsFactors = FALSE)

# The two momentary depression-content items are: Q5 (nothing to look forward
# to) and Q6 (anhedonia). The source codebook is retained in data_raw/fried_2022.
required_ema <- c("ID", "Scheduled", "Day", "Q5", "Q6")
required_survey <- c(
  "ID", "Pre3", "Pre5", "Pre10", "Pre13", "Pre16", "Pre17", "Pre21",
  "Post40", "Post42", "Post47", "Post50", "Post53", "Post54", "Post58"
)
stopifnot(all(required_ema %in% names(ema)), all(required_survey %in% names(survey)))

ema$day_number <- as.integer(as.Date(ema$Day) - min(as.Date(ema$Day), na.rm = TRUE)) + 1L
ema$momentary_depression <- rowMeans(ema[c("Q5", "Q6")], na.rm = FALSE)
ema <- ema[ema$day_number <= 7L & is.finite(ema$momentary_depression), c(required_ema, "momentary_depression")]

make_person_summary <- function(d) {
  d <- d[order(d$Scheduled), ]
  z <- as.numeric(scale(d$momentary_depression))
  same_day_lag <- c(as.character(d$Day[-1]) == as.character(d$Day[-nrow(d)]), FALSE)
  lag_index <- which(same_day_lag)
  usable_lag <- length(lag_index) >= 8L &&
    is.finite(stats::sd(z)) && stats::sd(z) > 0 &&
    stats::sd(z[lag_index]) > 0 && stats::sd(z[lag_index + 1L]) > 0
  inertia <- if (usable_lag) stats::cor(z[lag_index], z[lag_index + 1L]) else NA_real_
  c(
    ema_observations = nrow(d),
    within_day_lag_pairs = length(lag_index),
    ema_depression_mean = mean(d$momentary_depression),
    ema_depression_inertia = inertia
  )
}

person <- lapply(split(ema, ema$ID), make_person_summary)
person <- data.frame(ID = names(person), do.call(rbind, person), row.names = NULL)

# DASS-21 depression items: 3, 5, 10, 13, 16, 17, 21. Subtract seven so the
# reported score is on the conventional 0--21 raw-item scale (before x2 scaling).
baseline_items <- c("Pre3", "Pre5", "Pre10", "Pre13", "Pre16", "Pre17", "Pre21")
post_items <- c("Post40", "Post42", "Post47", "Post50", "Post53", "Post54", "Post58")
survey$baseline_dass_depression <- rowSums(survey[baseline_items]) - length(baseline_items)
survey$post_dass_depression <- rowSums(survey[post_items]) - length(post_items)

analysis_data <- merge(
  person,
  survey[c("ID", "baseline_dass_depression", "post_dass_depression")],
  by = "ID"
)
analysis_data <- analysis_data[complete.cases(analysis_data), ]

fit_models <- function(d) {
  m0 <- stats::lm(post_dass_depression ~ baseline_dass_depression, data = d)
  m1 <- stats::lm(post_dass_depression ~ baseline_dass_depression + ema_depression_mean, data = d)
  m2 <- stats::lm(post_dass_depression ~ baseline_dass_depression + ema_depression_mean + ema_depression_inertia, data = d)
  stats::setNames(c(
    nrow(d),
    summary(m0)$r.squared,
    summary(m1)$r.squared,
    summary(m2)$r.squared,
    summary(m1)$r.squared - summary(m0)$r.squared,
    summary(m2)$r.squared - summary(m1)$r.squared,
    stats::coef(m2)["ema_depression_inertia"],
    summary(m2)$coefficients["ema_depression_inertia", "Pr(>|t|)"],
    stats::coef(m2)["ema_depression_mean"],
    summary(m2)$coefficients["ema_depression_mean", "Pr(>|t|)"]
  ), c(
    "n", "r2_baseline", "r2_mean", "r2_mean_inertia", "delta_r2_mean",
    "delta_r2_inertia", "beta_inertia", "p_inertia", "beta_mean", "p_mean"
  ))
}

point <- fit_models(analysis_data)

# The apparent R2 analysis above quantifies within-sample explanatory fit.  To
# assess generalization without tuning any hyperparameters, we additionally use
# repeated participant-level five-fold cross-validation with the three model
# specifications fixed in advance.  Variation across re-splits is reported as
# split variation, not as a population confidence interval.
repeated_cv <- function(d, repeats = 500L, folds = 5L, seed = 20261123L) {
  set.seed(seed)
  formulas <- list(
    baseline = post_dass_depression ~ baseline_dass_depression,
    mean = post_dass_depression ~ baseline_dass_depression + ema_depression_mean,
    mean_inertia = post_dass_depression ~ baseline_dass_depression + ema_depression_mean + ema_depression_inertia
  )
  out <- vector("list", repeats)
  y <- d$post_dass_depression
  for (r in seq_len(repeats)) {
    fold_id <- sample(rep(seq_len(folds), length.out = nrow(d)))
    pred <- lapply(formulas, function(x) rep(NA_real_, nrow(d)))
    for (f in seq_len(folds)) {
      train <- d[fold_id != f, , drop = FALSE]
      test <- d[fold_id == f, , drop = FALSE]
      for (nm in names(formulas)) {
        fit <- stats::lm(formulas[[nm]], data = train)
        pred[[nm]][fold_id == f] <- stats::predict(fit, newdata = test)
      }
    }
    metrics <- unlist(lapply(pred, function(p) c(
      oof_r2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2),
      oof_rmse = sqrt(mean((y - p)^2))
    )))
    names(metrics) <- sub("\\.", "_", names(metrics))
    out[[r]] <- c(replicate = r, metrics)
  }
  do.call(rbind, out)
}

cv_draws <- repeated_cv(analysis_data)
cv_summary <- data.frame(
  metric = c(
    "baseline_oof_r2", "mean_oof_r2", "mean_inertia_oof_r2",
    "mean_delta_oof_r2_vs_baseline", "inertia_delta_oof_r2_vs_mean",
    "baseline_oof_rmse", "mean_oof_rmse", "mean_inertia_oof_rmse"
  ),
  median = c(
    stats::median(cv_draws[, "baseline_oof_r2"]),
    stats::median(cv_draws[, "mean_oof_r2"]),
    stats::median(cv_draws[, "mean_inertia_oof_r2"]),
    stats::median(cv_draws[, "mean_oof_r2"] - cv_draws[, "baseline_oof_r2"]),
    stats::median(cv_draws[, "mean_inertia_oof_r2"] - cv_draws[, "mean_oof_r2"]),
    stats::median(cv_draws[, "baseline_oof_rmse"]),
    stats::median(cv_draws[, "mean_oof_rmse"]),
    stats::median(cv_draws[, "mean_inertia_oof_rmse"])
  ),
  split_q025 = c(
    stats::quantile(cv_draws[, "baseline_oof_r2"], .025),
    stats::quantile(cv_draws[, "mean_oof_r2"], .025),
    stats::quantile(cv_draws[, "mean_inertia_oof_r2"], .025),
    stats::quantile(cv_draws[, "mean_oof_r2"] - cv_draws[, "baseline_oof_r2"], .025),
    stats::quantile(cv_draws[, "mean_inertia_oof_r2"] - cv_draws[, "mean_oof_r2"], .025),
    stats::quantile(cv_draws[, "baseline_oof_rmse"], .025),
    stats::quantile(cv_draws[, "mean_oof_rmse"], .025),
    stats::quantile(cv_draws[, "mean_inertia_oof_rmse"], .025)
  ),
  split_q975 = c(
    stats::quantile(cv_draws[, "baseline_oof_r2"], .975),
    stats::quantile(cv_draws[, "mean_oof_r2"], .975),
    stats::quantile(cv_draws[, "mean_inertia_oof_r2"], .975),
    stats::quantile(cv_draws[, "mean_oof_r2"] - cv_draws[, "baseline_oof_r2"], .975),
    stats::quantile(cv_draws[, "mean_inertia_oof_r2"] - cv_draws[, "mean_oof_r2"], .975),
    stats::quantile(cv_draws[, "baseline_oof_rmse"], .975),
    stats::quantile(cv_draws[, "mean_oof_rmse"], .975),
    stats::quantile(cv_draws[, "mean_inertia_oof_rmse"], .975)
  ),
  row.names = NULL
)
write.csv(cv_draws, file.path(result_dir, "fried_2022_external_validation_repeated_cv.csv"), row.names = FALSE)
write.csv(cv_summary, file.path(result_dir, "fried_2022_external_validation_repeated_cv_summary.csv"), row.names = FALSE)

# Participant bootstrap quantifies sampling uncertainty; repeated-CV split
# variation is deliberately not substituted for population uncertainty.
set.seed(20261122)
bootstrap_draws <- 2000L
boot <- replicate(bootstrap_draws, {
  draw <- analysis_data[sample.int(nrow(analysis_data), nrow(analysis_data), replace = TRUE), ]
  tryCatch(fit_models(draw), error = function(e) rep(NA_real_, length(point)))
})
boot <- t(boot)
colnames(boot) <- names(point)
ci <- t(apply(boot, 2, stats::quantile, probs = c(.025, .975), na.rm = TRUE, names = FALSE))

summary_out <- data.frame(
  metric = names(point),
  estimate = as.numeric(point),
  bootstrap_ci_low = ci[names(point), 1],
  bootstrap_ci_high = ci[names(point), 2],
  row.names = NULL
)
write.csv(summary_out,
  file.path(result_dir, "fried_2022_external_validation_summary.csv"),
  row.names = FALSE
)

coverage_out <- data.frame(
  source_participants = length(unique(read.csv(ema_file, stringsAsFactors = FALSE)$ID)),
  participants_with_early_ema = nrow(person),
  analytic_participants = nrow(analysis_data),
  median_early_ema_observations = stats::median(analysis_data$ema_observations),
  median_early_within_day_lag_pairs = stats::median(analysis_data$within_day_lag_pairs),
  min_early_ema_observations = min(analysis_data$ema_observations),
  min_early_within_day_lag_pairs = min(analysis_data$within_day_lag_pairs)
)
write.csv(coverage_out,
  file.path(result_dir, "fried_2022_external_validation_coverage.csv"),
  row.names = FALSE
)

report <- c(
  "# Fried et al. (2022) external-scale validation — exploratory feasibility result",
  "",
  "## Fixed design",
  "",
  "The predictor window is days 1–7 of the open 14-day EMA study (four scheduled prompts/day). The criterion is the exit DASS-21 depression subscale, which asks about the subsequent week. The comparison sequence is: baseline DASS depression; + early EMA depression mean; + early EMA within-day lag-1 inertia. The momentary depression composite is the mean of the two depression-content items (Q5, Q6). Inertia uses adjacent, same-day scheduled observations only. Inclusion requires at least 8 usable within-day lag pairs and nonzero within-person variation.",
  "",
  "## Result",
  "",
  sprintf("Analytic n = %d. Early EMA mean increased R² over baseline by %.3f (bootstrap 95%% CI %.3f to %.3f). Adding inertia changed R² by %.3f (bootstrap 95%% CI %.3f to %.3f); its unstandardized coefficient was %.3f (p = %.3f).", point[["n"]], point[["delta_r2_mean"]], ci["delta_r2_mean", 1], ci["delta_r2_mean", 2], point[["delta_r2_inertia"]], ci["delta_r2_inertia", 1], ci["delta_r2_inertia", 2], point[["beta_inertia"]], point[["p_inertia"]]),
  sprintf("With fixed model specifications, repeated person-level five-fold cross-validation gave a median out-of-fold R² change of %.3f for adding the EMA mean over baseline and %.3f for adding inertia over the mean. The corresponding 2.5th–97.5th percentiles across repeated fold assignments were %.3f to %.3f and %.3f to %.3f, respectively; these ranges describe split variation, not population confidence intervals.", cv_summary$median[cv_summary$metric == "mean_delta_oof_r2_vs_baseline"], cv_summary$median[cv_summary$metric == "inertia_delta_oof_r2_vs_mean"], cv_summary$split_q025[cv_summary$metric == "mean_delta_oof_r2_vs_baseline"], cv_summary$split_q975[cv_summary$metric == "mean_delta_oof_r2_vs_baseline"], cv_summary$split_q025[cv_summary$metric == "inertia_delta_oof_r2_vs_mean"], cv_summary$split_q975[cv_summary$metric == "inertia_delta_oof_r2_vs_mean"]),
  "",
  "## Decision boundary",
  "",
  "This is supportive replication/feasibility evidence only: it is small, unpreregistered, based on a convenience student sample, and its exit criterion is an independent retrospective scale rather than a clinical or functional endpoint. It must not be represented as confirmation, a clinical-screening result, or a general null effect of inertia. It does, however, justify seeking a larger independent ESM-plus-external-outcome replication under a preregistered protocol.",
  "",
  "Source: Fried, Papanikolaou, & Epskamp (2022), open OSF archive https://osf.io/erp7v/."
)
writeLines(report, file.path(result_dir, "fried_2022_external_validation_feasibility.md"))

message("Wrote results to: ", result_dir)
