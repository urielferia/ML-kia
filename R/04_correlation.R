# Script: 04_correlation.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)

pearson_test <- cor.test(df$years_experience, df$salary_usd, method = "pearson")
spearman_test <- cor.test(df$years_experience, df$salary_usd, method = "spearman", exact = FALSE)

corr_summary <- data.frame(
  Method = c("Pearson", "Spearman"),
  Variable_X = "years_experience",
  Variable_Y = "salary_usd",
  Estimate = c(as.numeric(pearson_test$estimate), as.numeric(spearman_test$estimate)),
  Statistic = c(as.numeric(pearson_test$statistic), as.numeric(spearman_test$statistic)),
  DF = c(as.numeric(pearson_test$parameter), NA),
  P_Value = c(pearson_test$p.value, spearman_test$p.value),
  CI_Lower_95 = c(pearson_test$conf.int[1], NA),
  CI_Upper_95 = c(pearson_test$conf.int[2], NA),
  Interpretation = c("Moderate positive linear relationship", "Moderate positive monotonic relationship"),
  stringsAsFactors = FALSE
)
write.csv(corr_summary, "results/correlation_results.csv", row.names = FALSE)

num_cols <- names(df)[sapply(df, is.numeric)]
num_cols_cont <- setdiff(num_cols, c("is_us_company", "remote_ratio"))

corr_mat <- cor(df[num_cols_cont], use = "complete.obs", method = "pearson")
corr_mat_df <- data.frame(Variable = rownames(corr_mat), round(corr_mat, 4), check.names = FALSE)
write.csv(corr_mat_df, "results/correlation_matrix.csv", row.names = FALSE)

cat(sprintf("[04 Correlation] Pearson r = %.4f (p = %.2e) | Spearman rho = %.4f (p = %.2e)\n",
            pearson_test$estimate, pearson_test$p.value, spearman_test$estimate, spearman_test$p.value))