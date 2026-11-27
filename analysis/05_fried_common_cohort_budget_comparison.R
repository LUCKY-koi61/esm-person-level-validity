#!/usr/bin/env Rscript

# Controlled sampling-budget sensitivity analysis for Fried et al. (2022).
# Every simulated design has a nested schedule: two scheduled prompts/day are
# contained in three prompts/day, which are contained in all four prompts/day.
# Within each simulated schedule, all three budgets are evaluated on the same
# participants who have valid mean and inertia estimates at every budget.
# This separates the comparison of observed budget conditions from changes in
# analytic-cohort membership. It remains a conditional resampling analysis of
# one realised study, not causal evidence that a higher budget improves utility.

options(stringsAsFactors = FALSE)
`%||%` <- function(x, y) if (is.null(x)) y else x
script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/05_fried_common_cohort_budget_comparison.R")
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
  adjacent <- c(as.character(d$Day[-1]) == as.character(d$Day[-nrow(d)]) &
                  d$beepvar[-1] == d$beepvar[-nrow(d)] + 1L, FALSE)
  idx <- which(adjacent)
  z <- as.numeric(scale(d$momentary_depression))
  usable <- length(idx) >= 5L && is.finite(stats::sd(z)) && stats::sd(z) > 0 &&
    stats::sd(z[idx]) > 0 && stats::sd(z[idx + 1L]) > 0
  c(observations = nrow(d), lag_pairs = length(idx), mean = mean(d$momentary_depression),
    inertia = if (usable) stats::cor(z[idx], z[idx + 1L]) else NA_real_)
}

make_budget_data <- function(slots) {
  sub <- merge(ema, slots, by = c("day_number", "beepvar"))
  ss <- lapply(split(sub, sub$ID), summarize_person)
  person <- data.frame(ID = names(ss), do.call(rbind, ss), row.names = NULL)
  out <- merge(person, survey, by = "ID")
  out[complete.cases(out), , drop = FALSE]
}

make_nested_design <- function() {
  # One pre-specified nested schedule is drawn per day and shared by every
  # participant.  The 2-prompt block is contained in the 3-prompt block.
  schedules <- lapply(seq_len(7L), function(day) {
    start3 <- sample.int(2L, 1L)
    start2 <- sample(c(start3, start3 + 1L), 1L)
    list(
      `14` = data.frame(day_number = day, beepvar = start2:(start2 + 1L)),
      `21` = data.frame(day_number = day, beepvar = start3:(start3 + 2L)),
      `28` = data.frame(day_number = day, beepvar = 1:4)
    )
  })
  lapply(c("14", "21", "28"), function(k) do.call(rbind, lapply(schedules, `[[`, k))) |>
    stats::setNames(c("14", "21", "28"))
}

paired_cv <- function(design_data, repeats = 30L, folds = 5L) {
  ids <- sort(Reduce(intersect, lapply(design_data, function(d) d$ID)))
  common <- lapply(design_data, function(d) {
    d <- d[d$ID %in% ids, , drop = FALSE]
    d[match(ids, d$ID), , drop = FALSE]
  })
  if (length(ids) < 25L) return(NULL)
  formulas <- list(
    baseline = post_dass_depression ~ baseline_dass_depression,
    mean = post_dass_depression ~ baseline_dass_depression + mean,
    mean_inertia = post_dass_depression ~ baseline_dass_depression + mean + inertia
  )
  out <- vector("list", repeats * 3L); at <- 1L
  for (r in seq_len(repeats)) {
    fold <- sample(rep(seq_len(folds), length.out = length(ids)))
    for (budget in names(common)) {
      d <- common[[budget]]; y <- d$post_dass_depression
      pred <- lapply(formulas, function(x) rep(NA_real_, nrow(d)))
      for (f in seq_len(folds)) {
        tr <- d[fold != f, , drop = FALSE]; te <- d[fold == f, , drop = FALSE]
        for (nm in names(formulas)) pred[[nm]][fold == f] <- predict(lm(formulas[[nm]], data = tr), te)
      }
      r2 <- vapply(pred, function(p) 1 - sum((y - p)^2) / sum((y - mean(y))^2), numeric(1))
      out[[at]] <- data.frame(
        cv_repeat = r, nominal_prompt_budget = as.integer(budget), common_n = length(ids),
        median_observations = median(d$observations), median_lag_pairs = median(d$lag_pairs),
        mean_delta_oof_r2 = r2[["mean"]] - r2[["baseline"]],
        inertia_delta_oof_r2 = r2[["mean_inertia"]] - r2[["mean"]],
        mean_minus_inertia_delta = (r2[["mean"]] - r2[["baseline"]]) - (r2[["mean_inertia"]] - r2[["mean"]])
      )
      at <- at + 1L
    }
  }
  do.call(rbind, out)
}

set.seed(20261123)
design_draws <- vector("list", 150L)
for (iteration in seq_len(150L)) {
  schedules <- make_nested_design()
  d <- lapply(schedules, make_budget_data)
  z <- paired_cv(d)
  if (!is.null(z)) {
    z$iteration <- iteration
    design_draws[[iteration]] <- z
  }
}
draws <- do.call(rbind, Filter(Negate(is.null), design_draws))

summarise_metric <- function(x, metric) data.frame(
  nominal_prompt_budget = unique(x$nominal_prompt_budget),
  common_n_median = median(x$common_n),
  realised_observations_median = median(x$median_observations),
  realised_lag_pairs_median = median(x$median_lag_pairs),
  metric = metric,
  median = median(x[[metric]]),
  paired_q025 = quantile(x[[metric]], .025),
  paired_q975 = quantile(x[[metric]], .975), row.names = NULL
)
summary <- do.call(rbind, unlist(lapply(c("mean_delta_oof_r2", "inertia_delta_oof_r2", "mean_minus_inertia_delta"),
  function(metric) lapply(split(draws, draws$nominal_prompt_budget), summarise_metric, metric = metric)), recursive = FALSE))

wide <- reshape(draws[, c("iteration", "cv_repeat", "nominal_prompt_budget", "mean_delta_oof_r2", "inertia_delta_oof_r2")],
                idvar = c("iteration", "cv_repeat"), timevar = "nominal_prompt_budget", direction = "wide")
pairwise <- do.call(rbind, lapply(c("mean_delta_oof_r2", "inertia_delta_oof_r2"), function(metric) {
  for_pair <- function(high, low) {
    v <- wide[[paste0(metric, ".", high)]] - wide[[paste0(metric, ".", low)]]
    data.frame(metric = metric, contrast = paste0(high, " minus ", low), median = median(v),
               paired_q025 = quantile(v, .025), paired_q975 = quantile(v, .975), row.names = NULL)
  }
  rbind(for_pair(21, 14), for_pair(28, 14), for_pair(28, 21))
}))

write.csv(draws, file.path(result_dir, "fried_2022_common_cohort_budget_cv_draws.csv"), row.names = FALSE)
write.csv(summary, file.path(result_dir, "fried_2022_common_cohort_budget_cv_summary.csv"), row.names = FALSE)
write.csv(pairwise, file.path(result_dir, "fried_2022_common_cohort_budget_pairwise_differences.csv"), row.names = FALSE)
cohort_audit <- unique(draws[c("iteration", "common_n")])
cohort_audit <- cohort_audit[order(cohort_audit$iteration), , drop = FALSE]
write.csv(cohort_audit, file.path(result_dir, "fried_2022_common_cohort_schedule_audit.csv"), row.names = FALSE)
print(summary, row.names = FALSE)
print(pairwise, row.names = FALSE)
print(summary(cohort_audit$common_n))
