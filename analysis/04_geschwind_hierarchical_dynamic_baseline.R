#!/usr/bin/env Rscript

# Hierarchical dynamic-estimator sensitivity analysis for Geschwind et al.
# (2013).  Unlike raw personwise correlations or Fisher-z shrinkage, this
# model estimates person-specific lagged slopes jointly with partial pooling:
# standardised sad(t+1) ~ standardised sad(t) + (0 + standardised sad(t) | id).
# It is a random-slope AR(1)-style baseline, not a latent-variable DSEM and not
# a correction for item-level measurement error.

options(stringsAsFactors = FALSE)
suppressPackageStartupMessages(library(lme4))

`%||%` <- function(x, y) if (is.null(x)) y else x
script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/04_geschwind_hierarchical_dynamic_baseline.R")
project_dir <- normalizePath(file.path(dirname(script_file), ".."), mustWork = FALSE)
data_file <- file.path(project_dir, "data_raw", "geschwind_2013", "0010_geschwind_ts.tsv")
result_dir <- file.path(project_dir, "results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

d <- read.delim(data_file, stringsAsFactors = FALSE)
d <- d[d$study_period == 0 & d$day >= 1 & d$day <= 6 & is.finite(d$sad),
       c("id", "day", "beep", "sad")]
d$window <- ifelse(d$day <= 3, "early", "late")

make_pairs <- function(x) {
  out <- lapply(split(x, interaction(x$id, x$window, drop = TRUE)), function(g) {
    g <- g[order(g$day, g$beep), , drop = FALSE]
    successive <- c(g$day[-1] == g$day[-nrow(g)] & g$beep[-1] == g$beep[-nrow(g)] + 1L, FALSE)
    i <- which(successive)
    if (length(i) < 8L || stats::sd(g$sad) == 0) return(NULL)
    data.frame(id = as.character(g$id[i]), window = g$window[1], x = g$sad[i], y = g$sad[i + 1L])
  })
  do.call(rbind, out)
}

fit_window <- function(pairs, window) {
  z <- pairs[pairs$window == window, , drop = FALSE]
  z$x <- ave(z$x, z$id, FUN = function(v) as.numeric(scale(v)))
  z$y <- ave(z$y, z$id, FUN = function(v) as.numeric(scale(v)))
  z <- z[is.finite(z$x) & is.finite(z$y), , drop = FALSE]
  fit <- lmer(y ~ x + (0 + x | id), data = z, REML = TRUE)
  person_slopes <- data.frame(id = rownames(coef(fit)$id), slope = coef(fit)$id[, "x"], row.names = NULL)
  list(slopes = person_slopes,
       random_slope_sd = attr(VarCorr(fit)$id, "stddev")[[1]],
       fixed_slope = unname(fixef(fit)["x"]),
       n_pairs = nrow(z), n_persons = length(unique(z$id)))
}

ranking_metrics <- function(x) {
  early <- fit_window(x, "early")
  late <- fit_window(x, "late")
  a <- merge(early$slopes, late$slopes, by = "id", suffixes = c("_early", "_late"))
  k <- ceiling(.10 * nrow(a))
  capture <- length(intersect(a$id[order(-a$slope_early, a$id)][seq_len(k)], a$id[order(-a$slope_late, a$id)][seq_len(k)])) / k
  c(rank_correlation = stats::cor(a$slope_early, a$slope_late, method = "spearman"),
    top_decile_recall = capture,
    analytic_participants = nrow(a),
    early_fixed_slope = early$fixed_slope, late_fixed_slope = late$fixed_slope,
    early_random_slope_sd = early$random_slope_sd, late_random_slope_sd = late$random_slope_sd,
    early_pairs = early$n_pairs, late_pairs = late$n_pairs)
}

pairs <- make_pairs(d)
point <- ranking_metrics(pairs)

# The bootstrap varies participants, not lagged observations. Duplicated people
# are renamed before re-fitting so that each drawn cluster remains a cluster.
set.seed(20261123)
ids <- unique(pairs$id)
boot <- replicate(500L, {
  draw <- sample(ids, length(ids), replace = TRUE)
  x <- do.call(rbind, lapply(seq_along(draw), function(i) {
    z <- pairs[pairs$id == draw[[i]], , drop = FALSE]
    z$id <- paste0("draw_", i)
    z
  }))
  tryCatch(ranking_metrics(x)[c("rank_correlation", "top_decile_recall")],
           error = function(e) c(rank_correlation = NA_real_, top_decile_recall = NA_real_))
})
boot <- t(boot)
ci <- t(apply(boot, 2, stats::quantile, probs = c(.025, .975), na.rm = TRUE, names = FALSE))

summary <- data.frame(
  metric = names(point), estimate = as.numeric(point),
  bootstrap_ci_low = NA_real_, bootstrap_ci_high = NA_real_, row.names = NULL
)
summary$bootstrap_ci_low[match(rownames(ci), summary$metric)] <- ci[, 1]
summary$bootstrap_ci_high[match(rownames(ci), summary$metric)] <- ci[, 2]
write.csv(summary, file.path(result_dir, "geschwind_hierarchical_dynamic_baseline_summary.csv"), row.names = FALSE)
print(summary, row.names = FALSE)
