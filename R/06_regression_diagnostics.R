# Script: 06_regression_diagnostics.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)
model_simple <- lm(salary_usd ~ years_experience, data = df)

fitted_vals <- fitted(model_simple)
raw_resids <- residuals(model_simple)
std_resids <- rstandard(model_simple)
cooks_d <- cooks.distance(model_simple)
leverage <- hatvalues(model_simple)

diag_df <- data.frame(
  years_experience = df$years_experience,
  salary_usd = df$salary_usd,
  fitted = fitted_vals,
  residual = raw_resids,
  std_residual = std_resids,
  cooks_distance = cooks_d,
  leverage = leverage,
  stringsAsFactors = FALSE
)
write.csv(diag_df, "results/simple_model_residuals.csv", row.names = FALSE)

mean_resid <- mean(raw_resids)
resid_sd <- sd(raw_resids)
resid_skew <- mean((raw_resids - mean(raw_resids))^3) / (resid_sd^3)
resid_kurt <- mean((raw_resids - mean(raw_resids))^4) / (resid_sd^4) - 3
het_cor <- cor.test(abs(raw_resids), fitted_vals)
threshold_cooks <- 4 / nrow(df)
influential_pts <- which(cooks_d > threshold_cooks)

diag_summary <- data.frame(
  Metric = c("Mean Residual", "Residual SD", "Residual Skewness",
             "Residual Excess Kurtosis", "Abs_Resid_vs_Fitted_r",
             "Cooks_Cutoff_4_over_n", "Num_Influential_Points",
             "Pct_Influential_Points", "Max_Cooks_D"),
  Value = c(mean_resid, resid_sd, resid_skew,
            resid_kurt, as.numeric(het_cor$estimate),
            threshold_cooks, length(influential_pts),
            (length(influential_pts) / nrow(df)) * 100, max(cooks_d)),
  stringsAsFactors = FALSE
)
write.csv(diag_summary, "results/diagnostics_summary.csv", row.names = FALSE)

cat(sprintf("[06 Diagnostics] Mean Residual: %.2e | Residual SD: $%.2f | Influential Points (Cook's D > 4/n): %d (%.2f%%)\n",
            mean_resid, resid_sd, length(influential_pts), (length(influential_pts) / nrow(df)) * 100))
