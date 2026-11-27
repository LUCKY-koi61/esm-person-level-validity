#!/usr/bin/env Rscript

# Paired bootstrap comparison of person-ranking performance in Geschwind et al.
# (2013). The same participant resamples are used for the sadness mean, raw
# lag-1 inertia, Fisher-z-shrunk inertia, and a hierarchical random-slope
# lagged estimator. The resulting intervals quantify differences between
# indicators rather than separate uncertainty intervals for each indicator.

options(stringsAsFactors = FALSE)
suppressPackageStartupMessages(library(lme4))
`%||%` <- function(x, y) if (is.null(x)) y else x
script_file <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- sub("^--file=", "", script_file[[1]] %||% "analysis/06_geschwind_paired_difference_inference.R")
project_dir <- normalizePath(file.path(dirname(script_file), ".."), mustWork = FALSE)
data_file <- file.path(project_dir, "data_raw", "geschwind_2013", "0010_geschwind_ts.tsv")
result_dir <- file.path(project_dir, "results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

d <- read.delim(data_file, stringsAsFactors = FALSE)
d <- d[d$study_period == 0 & d$day >= 1 & d$day <= 6 & is.finite(d$sad), c("id", "day", "beep", "sad")]
d$window <- ifelse(d$day <= 3, "early", "late")

summarize_window <- function(x) {
  x <- x[order(x$day, x$beep), , drop = FALSE]
  adjacent <- c(x$day[-1] == x$day[-nrow(x)] & x$beep[-1] == x$beep[-nrow(x)] + 1L, FALSE)
  idx <- which(adjacent); z <- as.numeric(scale(x$sad))
  usable <- length(idx) >= 8L && is.finite(stats::sd(z)) && stats::sd(z) > 0 &&
    stats::sd(z[idx]) > 0 && stats::sd(z[idx + 1L]) > 0
  c(observations = nrow(x), lag_pairs = length(idx), mean = mean(x$sad),
    inertia = if (usable) stats::cor(z[idx], z[idx + 1L]) else NA_real_)
}

window_list <- lapply(split(d, interaction(d$id, d$window, drop = TRUE)), summarize_window)
window_df <- data.frame(key = names(window_list), do.call(rbind, window_list), row.names = NULL)
parts <- do.call(rbind, strsplit(window_df$key, "\\."))
window_df$id <- parts[, 1]; window_df$window <- parts[, 2]
early <- window_df[window_df$window == "early", c("id", "lag_pairs", "mean", "inertia")]
late <- window_df[window_df$window == "late", c("id", "lag_pairs", "mean", "inertia")]
names(early)[-1] <- paste0(names(early)[-1], "_early")
names(late)[-1] <- paste0(names(late)[-1], "_late")
summary_data <- merge(early, late, by = "id")
summary_data <- summary_data[complete.cases(summary_data), , drop = FALSE]

make_pairs <- function(x) {
  z <- lapply(split(x, interaction(x$id, x$window, drop = TRUE)), function(g) {
    g <- g[order(g$day, g$beep), , drop = FALSE]
    adjacent <- c(g$day[-1] == g$day[-nrow(g)] & g$beep[-1] == g$beep[-nrow(g)] + 1L, FALSE)
    i <- which(adjacent)
    if (length(i) < 8L || stats::sd(g$sad) == 0) return(NULL)
    data.frame(id = as.character(g$id[i]), window = g$window[1], x = g$sad[i], y = g$sad[i + 1L])
  })
  do.call(rbind, z)
}
pairs <- make_pairs(d)
pairs <- pairs[pairs$id %in% summary_data$id, , drop = FALSE]

eb_shrink <- function(x, n_pairs) {
  z <- atanh(pmin(pmax(x, -0.999999), 0.999999)); s2 <- 1 / (n_pairs - 3)
  w <- 1 / s2; mu <- sum(w * z) / sum(w); q <- sum(w * (z - mu)^2)
  c_term <- sum(w) - sum(w^2) / sum(w); tau2 <- max(0, (q - (length(z) - 1)) / c_term)
  if (tau2 <= 1e-12) return(rep(tanh(mu), length(x)))
  tanh((z / s2 + mu / tau2) / (1 / s2 + 1 / tau2))
}

rank_tail <- function(a, b, ids) {
  k <- ceiling(.10 * length(ids))
  c(rank = stats::cor(a, b, method = "spearman"),
    tail = length(intersect(ids[order(-a, ids)][seq_len(k)], ids[order(-b, ids)][seq_len(k)])) / k)
}

hierarchical_slopes <- function(p, window) {
  z <- p[p$window == window, , drop = FALSE]
  z$x <- ave(z$x, z$id, FUN = function(v) as.numeric(scale(v)))
  z$y <- ave(z$y, z$id, FUN = function(v) as.numeric(scale(v)))
  z <- z[is.finite(z$x) & is.finite(z$y), , drop = FALSE]
  fit <- lmer(y ~ x + (0 + x | id), data = z, REML = TRUE)
  data.frame(id = rownames(coef(fit)$id), value = coef(fit)$id[, "x"], row.names = NULL)
}

all_metrics <- function(s, p) {
  ids <- s$id
  mean_m <- rank_tail(s$mean_early, s$mean_late, ids)
  raw_m <- rank_tail(s$inertia_early, s$inertia_late, ids)
  eb_m <- rank_tail(eb_shrink(s$inertia_early, s$lag_pairs_early), eb_shrink(s$inertia_late, s$lag_pairs_late), ids)
  he <- hierarchical_slopes(p, "early"); hl <- hierarchical_slopes(p, "late")
  h <- merge(he, hl, by = "id", suffixes = c("_early", "_late"))
  hier_m <- rank_tail(h$value_early, h$value_late, h$id)
  c(mean_rank = mean_m[["rank"]], raw_rank = raw_m[["rank"]], eb_rank = eb_m[["rank"]], hier_rank = hier_m[["rank"]],
    mean_tail = mean_m[["tail"]], raw_tail = raw_m[["tail"]], eb_tail = eb_m[["tail"]], hier_tail = hier_m[["tail"]],
    mean_minus_raw_rank = mean_m[["rank"]] - raw_m[["rank"]],
    mean_minus_eb_rank = mean_m[["rank"]] - eb_m[["rank"]],
    mean_minus_hier_rank = mean_m[["rank"]] - hier_m[["rank"]],
    mean_minus_raw_tail = mean_m[["tail"]] - raw_m[["tail"]],
    mean_minus_eb_tail = mean_m[["tail"]] - eb_m[["tail"]],
    mean_minus_hier_tail = mean_m[["tail"]] - hier_m[["tail"]])
}

point <- all_metrics(summary_data, pairs)
set.seed(20261123)
ids <- summary_data$id
boot <- replicate(1000L, {
  draw <- sample(ids, length(ids), replace = TRUE)
  s <- do.call(rbind, lapply(seq_along(draw), function(i) {
    z <- summary_data[summary_data$id == draw[[i]], , drop = FALSE]; z$id <- paste0("draw_", i); z
  }))
  p <- do.call(rbind, lapply(seq_along(draw), function(i) {
    z <- pairs[pairs$id == draw[[i]], , drop = FALSE]; z$id <- paste0("draw_", i); z
  }))
  tryCatch(all_metrics(s, p), error = function(e) rep(NA_real_, length(point)))
})
boot <- t(boot); colnames(boot) <- names(point)
ci <- t(apply(boot, 2, stats::quantile, probs = c(.025, .975), na.rm = TRUE, names = FALSE))
out <- data.frame(metric = names(point), estimate = as.numeric(point),
                  bootstrap_ci_low = ci[names(point), 1], bootstrap_ci_high = ci[names(point), 2],
                  n_bootstrap_valid = colSums(is.finite(boot))[names(point)], row.names = NULL)
write.csv(out, file.path(result_dir, "geschwind_paired_difference_inference.csv"), row.names = FALSE)
# Retain every bootstrap draw so figures and any later audit can be reproduced
# without recalculating 1,000 mixed-model fits.
write.csv(as.data.frame(boot),
          file.path(result_dir, "geschwind_paired_difference_bootstrap_draws.csv"),
          row.names = FALSE)
print(out, row.names = FALSE)
