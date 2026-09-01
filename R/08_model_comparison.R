# Script: 08_model_comparison.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)

df$industry <- factor(df$industry)
df$industry <- relevel(df$industry, ref = "Technology")
df$company_size <- factor(df$company_size, levels = c("M", "S", "L"))
df$employment_type <- factor(df$employment_type)
df$employment_type <- relevel(df$employment_type, ref = "Full-time")
df$education_level <- factor(df$education_level)
df$education_level <- relevel(df$education_level, ref = "Bachelors")

model_simple <- lm(salary_usd ~ years_experience, data = df)
model_multiple <- lm(salary_usd ~ years_experience + industry + company_size +
                       employment_type + education_level + is_us_company +
                       manages_people, data = df)

summary_s <- summary(model_simple)
summary_m <- summary(model_multiple)

comp_df <- data.frame(
  Metric = c(
    "Model Formula",
    "Number of Predictors (k)",
    "Sample Size (N)",
    "R-Squared (R2)",
    "Adjusted R-Squared (Adj R2)",
    "Residual Standard Error (RSE, $)",
    "F-Statistic",
    "Model p-value",
    "years_experience Slope (b1, $)",
    "years_experience Std Error ($)",
    "years_experience t-value",
    "years_experience p-value",
    "AIC",
    "BIC"
  ),
  Simple_Model = c(
    "salary_usd ~ years_experience",
    "1",
    as.character(nrow(df)),
    sprintf("%.4f (%.2f%%)", summary_s$r.squared, summary_s$r.squared * 100),
    sprintf("%.4f (%.2f%%)", summary_s$adj.r.squared, summary_s$adj.r.squared * 100),
    sprintf("$%.2f", summary_s$sigma),
    sprintf("%.2f (df1=%d, df2=%d)", summary_s$fstatistic[1], summary_s$fstatistic[2], summary_s$fstatistic[3]),
    sprintf("%.4e", pf(summary_s$fstatistic[1], summary_s$fstatistic[2], summary_s$fstatistic[3], lower.tail = FALSE)),
    sprintf("$%.2f", coef(summary_s)["years_experience", "Estimate"]),
    sprintf("$%.2f", coef(summary_s)["years_experience", "Std. Error"]),
    sprintf("%.2f", coef(summary_s)["years_experience", "t value"]),
    sprintf("%.4e", coef(summary_s)["years_experience", "Pr(>|t|)"]),
    sprintf("%.2f", AIC(model_simple)),
    sprintf("%.2f", BIC(model_simple))
  ),
  Multiple_Model = c(
    "salary_usd ~ years_exp + industry + size + type + edu + US + mgr",
    "7 (20 slope params)",
    as.character(nrow(df)),
    sprintf("%.4f (%.2f%%)", summary_m$r.squared, summary_m$r.squared * 100),
    sprintf("%.4f (%.2f%%)", summary_m$adj.r.squared, summary_m$adj.r.squared * 100),
    sprintf("$%.2f", summary_m$sigma),
    sprintf("%.2f (df1=%d, df2=%d)", summary_m$fstatistic[1], summary_m$fstatistic[2], summary_m$fstatistic[3]),
    sprintf("%.4e", pf(summary_m$fstatistic[1], summary_m$fstatistic[2], summary_m$fstatistic[3], lower.tail = FALSE)),
    sprintf("$%.2f", coef(summary_m)["years_experience", "Estimate"]),
    sprintf("$%.2f", coef(summary_m)["years_experience", "Std. Error"]),
    sprintf("%.2f", coef(summary_m)["years_experience", "t value"]),
    sprintf("%.4e", coef(summary_m)["years_experience", "Pr(>|t|)"]),
    sprintf("%.2f", AIC(model_multiple)),
    sprintf("%.2f", BIC(model_multiple))
  ),
  stringsAsFactors = FALSE
)
write.csv(comp_df, "results/model_comparison.csv", row.names = FALSE)

nested_anova <- anova(model_simple, model_multiple)
anova_df <- data.frame(
  Res_Df = nested_anova$Res.Df,
  RSS = nested_anova$RSS,
  Df_Diff = nested_anova$Df,
  Sum_of_Sq_Diff = nested_anova$`Sum of Sq`,
  F_Statistic = nested_anova$F,
  Pr_F = nested_anova$`Pr(>F)`
)
write.csv(anova_df, "results/anova_nested_comparison.csv", row.names = FALSE)

cat(sprintf("[08 Comparison] R2: %.4f -> %.4f | RSE: $%.2f -> $%.2f | Nested ANOVA F = %.2f (p = %.2e)\n",
            summary_s$r.squared, summary_m$r.squared, summary_s$sigma, summary_m$sigma,
            nested_anova$F[2], nested_anova$`Pr(>F)`[2]))
