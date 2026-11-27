#!/usr/bin/env Rscript

# Sampling-budget sensitivity analysis for the exploratory Fried et al. (2022)
# external-scale study.  The calendar horizon is held constant (days 1--7).
# At each simulated design, every participant is offered the same number of
# scheduled prompts per day (two, three, or four).  For two- and three-prompt
# designs, a contiguous block of prompt slots is selected independently for
# each day and shared across participants.  This preserves the scheduled
# within-day adjacency required by the lag-1 estimator while allowing prompt
# timing to vary across simulated designs.  It is a resampling sensitivity
# analysis of this realised data set, not a population confidence interval or
# a general minimum-sampling recommendation.

options(stringsAsFactors = FALSE)

`%||%` <- function(x, y) if (is.null(x)) y else x
script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/03_fried_sampling_budget_utility.R")
project_dir <- normalizePath(file.path(dirname(script_file), ".."), mustWork = FALSE)
data_dir <- file.path(project_dir, "data_raw", "fried_2022")
result_dir <- file.path(project_dir, "results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

ema <- read.csv(file.path(data_dir, "clean_ema.csv"), stringsAsFactors = FALSE)
survey <- read.csv(file.path(data_dir, "clean_prepost.csv"), stringsAsFactors = FALSE)

baseline_items <- c("Pre3", "Pre5", "Pre10", "Pre13", "Pre16", "Pre17", "Pre21")
post_items <- c("Post40", "Post42", "Post47", "Post50", "Post53", "Post54", "Post58")
survey$baseline_dass_depression <- rowSums(survey[baseline_items]) - length(baseline_items)
survey$post_dass_depression <- rowSums(survey[post_items]) - length(post_items)
survey <- survey[c("ID", "baseline_dass_depression", "post_dass_depression")]

ema$day_number <- as.integer(as.Date(ema$Day) - min(as.Date(ema$Day), na.rm = TRUE)) + 1L
ema$momentary_depression <- rowMeans(ema[c("Q5", "Q6")], na.rm = FALSE)
ema <- ema[ema$day_number <= 7L & is.finite(ema$momentary_depression),
           c("ID", "Day", "day_number", "beepvar", "momentary_depression")]

summarize_person <- function(d) {
  d <- d[order(d$Day, d$beepvar), , drop = FALSE]
  if (nrow(d) < 4L) return(c(observations = nrow(d), lag_pairs = 0, mean = NA_real_, inertia = NA_real_))
  successive <- c(
    as.character(d$Day[-1]) == as.character(d$Day[-nrow(d)]) &
      d$beepvar[-1] == d$beepvar[-nrow(d)] + 1L,
    FALSE
  )
  idx <- which(successive)
  z <- as.numeric(scale(d$momentary_depression))
  ok <- length(idx) >= 5L && is.finite(stats::sd(z)) && stats::sd(z) > 0 &&
    stats::sd(z[idx]) > 0 && stats::sd(z[idx + 1L]) > 0
  c(observations = nrow(d), lag_pairs = length(idx), mean = mean(d$momentary_depression),
    inertia = if (ok) stats::cor(z[idx], z[idx + 1L]) else NA_real_)
}

make_data <- function(prompts_per_day, rng) {
  # One schedule is drawn per day and is applied to the complete cohort.
  # This treats time-of-day as a design feature, rather than selecting a
  # different favourable segment for each participant.
  slots <- lapply(seq_len(7L), function(day) {
    start <- if (prompts_per_day == 4L) 1L else sample.int(5L - prompts_per_day, 1L)
    data.frame(day_number = day, beepvar = start:(start + prompts_per_day - 1L))
  })
  slots <- do.call(rbind, slots)
  sub <- merge(ema, slots, by = c("day_number", "beepvar"))
  ss <- lapply(split(sub, sub$ID), summarize_person)
  person <- data.frame(ID = names(ss), do.call(rbind, ss), row.names = NULL)
  out <- merge(person, survey, by = "ID")
  out <- out[complete.cases(out), , drop = FALSE]
  list(data = out, slots = slots)
}

cv_delta <- function(d, repeats = 50L, folds = 5L) {
  if (nrow(d) < 25L) return(c(n = nrow(d), mean_delta_oof_r2 = NA_real_, inertia_delta_oof_r2 = NA_real_))
  y <- d$post_dass_depression
  md <- numeric(repeats); id <- numeric(repeats)
  for (r in seq_len(repeats)) {
    fold <- sample(rep(seq_len(folds), length.out = nrow(d)))
    p0 <- p1 <- p2 <- rep(NA_real_, nrow(d))
    for (f in seq_len(folds)) {
      tr <- d[fold != f, , drop = FALSE]; te <- d[fold == f, , drop = FALSE]
      p0[fold == f] <- predict(lm(post_dass_depression ~ baseline_dass_depression, data = tr), te)
      p1[fold == f] <- predict(lm(post_dass_depression ~ baseline_dass_depression + mean, data = tr), te)
      p2[fold == f] <- predict(lm(post_dass_depression ~ baseline_dass_depression + mean + inertia, data = tr), te)
    }
    r20 <- 1 - sum((y - p0)^2) / sum((y - mean(y))^2)
    r21 <- 1 - sum((y - p1)^2) / sum((y - mean(y))^2)
    r22 <- 1 - sum((y - p2)^2) / sum((y - mean(y))^2)
    md[r] <- r21 - r20; id[r] <- r22 - r21
  }
  c(n = nrow(d), mean_delta_oof_r2 = median(md), inertia_delta_oof_r2 = median(id))
}

set.seed(20261123)
draws <- lapply(c(2L, 3L, 4L), function(budget) {
  do.call(rbind, lapply(seq_len(150L), function(iteration) {
    z <- make_data(budget, .Random.seed)
    cv <- cv_delta(z$data)
    c(prompts_per_day = budget, nominal_prompt_budget = 7L * budget, iteration = iteration,
      median_observations = if (nrow(z$data)) median(z$data$observations) else NA_real_,
      median_lag_pairs = if (nrow(z$data)) median(z$data$lag_pairs) else NA_real_,
      cv)
  }))
})
draws <- as.data.frame(do.call(rbind, draws))

summary <- do.call(rbind, lapply(split(draws, draws$nominal_prompt_budget), function(x) {
  data.frame(
    nominal_prompt_budget = unique(x$nominal_prompt_budget),
    prompts_per_day = unique(x$prompts_per_day),
    median_analytic_n = median(x$n, na.rm = TRUE),
    median_realized_observations = median(x$median_observations, na.rm = TRUE),
    median_realized_lag_pairs = median(x$median_lag_pairs, na.rm = TRUE),
    mean_delta_oof_r2_median = median(x$mean_delta_oof_r2, na.rm = TRUE),
    mean_delta_oof_r2_q025 = quantile(x$mean_delta_oof_r2, .025, na.rm = TRUE),
    mean_delta_oof_r2_q975 = quantile(x$mean_delta_oof_r2, .975, na.rm = TRUE),
    inertia_delta_oof_r2_median = median(x$inertia_delta_oof_r2, na.rm = TRUE),
    inertia_delta_oof_r2_q025 = quantile(x$inertia_delta_oof_r2, .025, na.rm = TRUE),
    inertia_delta_oof_r2_q975 = quantile(x$inertia_delta_oof_r2, .975, na.rm = TRUE),
    row.names = NULL
  )
}))

write.csv(draws, file.path(result_dir, "fried_2022_sampling_budget_cv_draws.csv"), row.names = FALSE)
write.csv(summary, file.path(result_dir, "fried_2022_sampling_budget_cv_summary.csv"), row.names = FALSE)
print(summary, row.names = FALSE)
