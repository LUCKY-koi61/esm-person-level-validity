#!/usr/bin/env Rscript

# Exploratory sensitivity of the reported Fried external-criterion analysis.
# The original eligibility, baseline, and 500 participant partitions are held fixed.
# Population shrinkage parameters and outcome regressions are fitted in the
# training fold. Held-out participants contribute only first-week EMA covariates
# and baseline DASS to prediction. No person-level outputs are written.

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
root <- normalizePath(file.path(dirname(script_file), ".."), mustWork = TRUE)
source_dir <- file.path(root, "data_raw", "fried_2022")
output_dir <- file.path(root, "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

ema <- read.csv(file.path(source_dir, "clean_ema.csv"))
survey <- read.csv(file.path(source_dir, "clean_prepost.csv"))
baseline_items <- c("Pre3", "Pre5", "Pre10", "Pre13", "Pre16", "Pre17", "Pre21")
post_items <- c("Post40", "Post42", "Post47", "Post50", "Post53", "Post54", "Post58")
survey$baseline <- rowSums(survey[baseline_items]) - length(baseline_items)
survey$outcome <- rowSums(survey[post_items]) - length(post_items)
day <- as.integer(as.Date(ema$Day) - min(as.Date(ema$Day), na.rm = TRUE)) + 1L
ema$symptom <- rowMeans(ema[c("Q5", "Q6")])
ema <- ema[day <= 7L & is.finite(ema$symptom), c("ID", "Scheduled", "Day", "symptom")]

make_pairs <- function(d) {
  d <- d[order(d$Scheduled), , drop = FALSE]
  if (nrow(d) < 9L) return(NULL)
  adjacent <- which(d$Day[-1L] == d$Day[-nrow(d)])
  if (length(adjacent) < 8L) return(NULL)
  x <- d$symptom[adjacent]
  y <- d$symptom[adjacent + 1L]
  if (sd(x) == 0 || sd(y) == 0) return(NULL)
  list(
    features = data.frame(ID = as.character(d$ID[1]), mean_score = mean(d$symptom),
                          sd_score = sd(d$symptom), raw = cor(x, y), pairs = length(x)),
    pairs = data.frame(ID = as.character(d$ID[1]), x = as.numeric(scale(x)), y = as.numeric(scale(y)))
  )
}

summaries <- lapply(split(ema, ema$ID), make_pairs)
features <- do.call(rbind, lapply(summaries, `[[`, "features"))
pairs <- do.call(rbind, lapply(summaries, `[[`, "pairs"))
d <- merge(features, survey[c("ID", "baseline", "outcome")], by = "ID")
d <- d[complete.cases(d), , drop = FALSE]
stopifnot(nrow(d) == 60L, !anyDuplicated(d$ID))

z <- atanh(pmin(pmax(d$raw, -0.999999), 0.999999))
sampling_var <- 1 / (d$pairs - 3)
slope_information <- d$pairs - 1
fit_fisher_prior <- function(i) {
  w <- 1 / sampling_var[i]
  mu <- weighted.mean(z[i], w)
  q <- sum(w * (z[i] - mu)^2)
  tau2 <- max(0, (q - (length(i) - 1)) / (sum(w) - sum(w^2) / sum(w)))
  list(mean = mu, variance = tau2)
}

fixed <- list(baseline = outcome ~ baseline, mean = outcome ~ baseline + mean_score,
              mean_raw = outcome ~ baseline + mean_score + raw,
              mean_sd = outcome ~ baseline + mean_score + sd_score,
              mean_sd_raw = outcome ~ baseline + mean_score + sd_score + raw,
              mean_sd_fisher = outcome ~ baseline + mean_score + sd_score + fisher,
              mean_sd_hier = outcome ~ baseline + mean_score + sd_score + hier)

set.seed(20261123L)
divisor <- sum((d$outcome - mean(d$outcome))^2)
repeats <- 500L
fold_count <- 5L
draws <- vector("list", repeats)
collapse_tolerance <- 1e-12
for (r in seq_len(repeats)) {
  fold_id <- sample(rep(seq_len(fold_count), length.out = nrow(d)))
  pred <- matrix(NA_real_, nrow(d), length(fixed), dimnames = list(NULL, names(fixed)))
  fisher_collapsed <- hier_collapsed <- hier_convergence <- 0L
  for (f in seq_len(fold_count)) {
    test <- which(fold_id == f)
    train <- which(fold_id != f)
    fisher <- fit_fisher_prior(train)
    training_pairs <- pairs[pairs$ID %in% d$ID[train], , drop = FALSE]
    # x and y are separately standardised from each person's first-week pairs.
    # After fitting the random-slope prior in training participants, use its
    # conditional mean for all slopes, including those of held-out participants.
    fit <- suppressMessages(lme4::lmer(y ~ 0 + x + (0 + x | ID), data = training_pairs, REML = TRUE))
    slope_mean <- unname(lme4::fixef(fit)[["x"]])
    slope_variance <- unname(as.matrix(lme4::VarCorr(fit)$ID)[1, 1])
    residual_variance <- sigma(fit)^2
    stopifnot(is.finite(slope_mean), is.finite(slope_variance), residual_variance > 0)
    convergence <- fit@optinfo$conv
    issues <- convergence$lme4$messages
    hier_convergence <- hier_convergence + as.integer(any(convergence$opt != 0) ||
      any(!grepl("boundary \\(singular\\)", issues)))
    fisher_collapsed <- fisher_collapsed + as.integer(fisher$variance <= collapse_tolerance)
    hier_collapsed <- hier_collapsed + as.integer(slope_variance <= collapse_tolerance)
    features_fold <- d
    fisher_weight <- fisher$variance / (fisher$variance + sampling_var)
    features_fold$fisher <- tanh(fisher$mean + fisher_weight * (z - fisher$mean))
    hier_weight <- slope_variance * slope_information / (slope_variance * slope_information + residual_variance)
    features_fold$hier <- slope_mean + hier_weight * (d$raw - slope_mean)
    for (nm in names(fixed)) {
      formula <- fixed[[nm]]
      # If there is no estimated between-person slope variance, the pooled
      # feature carries no information across people. Use the simple comparator.
      if ((nm == "mean_sd_fisher" && fisher$variance <= collapse_tolerance) ||
          (nm == "mean_sd_hier" && slope_variance <= collapse_tolerance)) {
        formula <- fixed$mean_sd
      }
      model <- lm(formula, data = features_fold[train, , drop = FALSE])
      stopifnot(!anyNA(coef(model)))
      pred[test, nm] <- predict(model, newdata = features_fold[test, , drop = FALSE])
    }
  }
  stopifnot(all(is.finite(pred)))
  error <- sweep(pred, 1, d$outcome, "-")
  r2 <- 1 - colSums(error^2) / divisor
  rmse <- sqrt(colMeans(error^2))
  draws[[r]] <- c(replicate = r, setNames(r2, paste0(names(r2), "_oof_r2")),
                  setNames(rmse, paste0(names(rmse), "_oof_rmse")),
                  fisher_zero_variance_folds = fisher_collapsed, hier_zero_variance_folds = hier_collapsed,
                  hier_convergence_flags = hier_convergence)
}

draws <- as.data.frame(do.call(rbind, draws))
contrasts <- cbind(
  mean_vs_baseline = draws$mean_oof_r2 - draws$baseline_oof_r2,
  raw_vs_mean = draws$mean_raw_oof_r2 - draws$mean_oof_r2,
  sd_vs_mean = draws$mean_sd_oof_r2 - draws$mean_oof_r2,
  raw_vs_mean_sd = draws$mean_sd_raw_oof_r2 - draws$mean_sd_oof_r2,
  fisher_vs_mean_sd = draws$mean_sd_fisher_oof_r2 - draws$mean_sd_oof_r2,
  hier_vs_mean_sd = draws$mean_sd_hier_oof_r2 - draws$mean_sd_oof_r2
)
intervals <- function(x) t(apply(x, 2, quantile, probs = c(.5, .025, .975)))
summary <- data.frame(contrast = colnames(contrasts), intervals(contrasts), row.names = NULL)
names(summary) <- c("contrast", "median_delta_oof_r2", "split_q025", "split_q975")

benchmark_file <- file.path(output_dir, "fried_2022_external_validation_repeated_cv.csv")
if (file.exists(benchmark_file)) {
  reference <- read.csv(benchmark_file)
  for (pair in list(c("baseline_oof_r2", "baseline_oof_r2"), c("mean_oof_r2", "mean_oof_r2"),
                    c("mean_raw_oof_r2", "mean_inertia_oof_r2"))) {
    stopifnot(max(abs(draws[[pair[1]]] - reference[[pair[2]]])) < 1e-10)
  }
}

write.csv(cbind(draws, contrasts), file.path(output_dir, "fried_2022_foldwise_inertia_cv_draws.csv"), row.names = FALSE)
write.csv(summary, file.path(output_dir, "fried_2022_foldwise_inertia_cv_summary.csv"), row.names = FALSE)
diagnostics <- data.frame(participants = nrow(d), repeats = repeats, folds = fold_count,
                          fisher_zero_variance_folds = sum(draws$fisher_zero_variance_folds),
                          hierarchical_zero_variance_folds = sum(draws$hier_zero_variance_folds),
                          hierarchical_convergence_flags = sum(draws$hier_convergence_flags))
write.csv(diagnostics, file.path(output_dir, "fried_2022_foldwise_inertia_cv_diagnostics.csv"), row.names = FALSE)
print(summary, row.names = FALSE)
print(diagnostics, row.names = FALSE)
