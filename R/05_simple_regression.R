# Script: 05_simple_regression.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)

model_simple <- lm(salary_usd ~ years_experience, data = df)
summary_s <- summary(model_simple)

coefs_s <- coef(summary_s)
ci_s <- confint(model_simple, level = 0.95)

coef_df <- data.frame(
  Term = rownames(coefs_s),
  Estimate = coefs_s[, "Estimate"],
  Std_Error = coefs_s[, "Std. Error"],
  t_value = coefs_s[, "t value"],
  p_value = coefs_s[, "Pr(>|t|)"],
  CI_Lower_95 = ci_s[, 1],
  CI_Upper_95 = ci_s[, 2],
  stringsAsFactors = FALSE
)
rownames(coef_df) <- NULL
write.csv(coef_df, "results/simple_model_summary.csv", row.names = FALSE)

f_stat <- summary_s$fstatistic
f_pvalue <- pf(f_stat[1], f_stat[2], f_stat[3], lower.tail = FALSE)

fit_df <- data.frame(
  Model = "Simple Linear Regression",
  Formula = "salary_usd ~ years_experience",
  N = nrow(df),
  R_Squared = summary_s$r.squared,
  Adj_R_Squared = summary_s$adj.r.squared,
  RSE = summary_s$sigma,
  F_Statistic = as.numeric(f_stat[1]),
  F_df1 = as.numeric(f_stat[2]),
  F_df2 = as.numeric(f_stat[3]),
  F_p_value = as.numeric(f_pvalue),
  stringsAsFactors = FALSE
)
write.csv(fit_df, "results/simple_model_fit.csv", row.names = FALSE)

cat(sprintf("[05 Simple Regression] Salary = $%.2f + $%.2f*(Experience) | R2 = %.4f | p = %.2e\n",
            coef_df$Estimate[1], coef_df$Estimate[2], summary_s$r.squared, coef_df$p_value[2]))
