# Script: 07_multiple_regression.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)

df$industry <- factor(df$industry)
df$industry <- relevel(df$industry, ref = "Technology")

df$company_size <- factor(df$company_size, levels = c("M", "S", "L"))

df$employment_type <- factor(df$employment_type)
df$employment_type <- relevel(df$employment_type, ref = "Full-time")

df$education_level <- factor(df$education_level)
df$education_level <- relevel(df$education_level, ref = "Bachelors")

model_multiple <- lm(salary_usd ~ years_experience + industry + company_size +
                       employment_type + education_level + is_us_company +
                       manages_people, data = df)

summary_m <- summary(model_multiple)

coefs_m <- coef(summary_m)
ci_m <- confint(model_multiple, level = 0.95)

coef_df_m <- data.frame(
  Term = rownames(coefs_m),
  Estimate = coefs_m[, "Estimate"],
  Std_Error = coefs_m[, "Std. Error"],
  t_value = coefs_m[, "t value"],
  p_value = coefs_m[, "Pr(>|t|)"],
  CI_Lower_95 = ci_m[, 1],
  CI_Upper_95 = ci_m[, 2],
  stringsAsFactors = FALSE
)
rownames(coef_df_m) <- NULL
write.csv(coef_df_m, "results/multiple_model_summary.csv", row.names = FALSE)

f_stat_m <- summary_m$fstatistic
f_pvalue_m <- pf(f_stat_m[1], f_stat_m[2], f_stat_m[3], lower.tail = FALSE)

fit_df_m <- data.frame(
  Model = "Multiple Linear Regression",
  Formula = "salary_usd ~ years_experience + industry + company_size + employment_type + education_level + is_us_company + manages_people",
  N = nrow(df),
  R_Squared = summary_m$r.squared,
  Adj_R_Squared = summary_m$adj.r.squared,
  RSE = summary_m$sigma,
  F_Statistic = as.numeric(f_stat_m[1]),
  F_df1 = as.numeric(f_stat_m[2]),
  F_df2 = as.numeric(f_stat_m[3]),
  F_p_value = as.numeric(f_pvalue_m),
  stringsAsFactors = FALSE
)
write.csv(fit_df_m, "results/multiple_model_fit.csv", row.names = FALSE)

calculate_vifs <- function(mod) {
  X <- model.matrix(mod)[, -1]
  var_names <- colnames(X)
  vifs <- numeric(length(var_names))
  names(vifs) <- var_names
  
  for (i in seq_along(var_names)) {
    y_col <- X[, i]
    x_others <- X[, -i, drop = FALSE]
    fit_i <- lm.fit(cbind(1, x_others), y_col)
    r2_i <- 1 - sum(fit_i$residuals^2) / sum((y_col - mean(y_col))^2)
    vifs[i] <- 1 / (1 - r2_i)
  }
  
  data.frame(
    Term = names(vifs),
    VIF = vifs,
    Tolerance = 1 / vifs,
    Collinearity_Status = ifelse(vifs < 5, "Low (Acceptable)", ifelse(vifs < 10, "Moderate", "High")),
    stringsAsFactors = FALSE
  )
}

vif_df <- calculate_vifs(model_multiple)
write.csv(vif_df, "results/vif_results.csv", row.names = FALSE)

res_df_m <- data.frame(
  salary_usd = df$salary_usd,
  fitted = fitted(model_multiple),
  residual = residuals(model_multiple),
  std_residual = rstandard(model_multiple),
  stringsAsFactors = FALSE
)
write.csv(res_df_m, "results/multiple_model_residuals.csv", row.names = FALSE)

exp_coef <- coef_df_m[coef_df_m$Term == "years_experience", ]
cat(sprintf("[07 Multiple Regression] R2 = %.4f (Adj R2 = %.4f) | Exp Slope = $%.2f (p = %.2e) | Max VIF = %.2f\n",
            summary_m$r.squared, summary_m$adj.r.squared, exp_coef$Estimate, exp_coef$p_value, max(vif_df$VIF)))
