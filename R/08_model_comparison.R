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

# Format & Print Equations
coef_s <- coef(model_simple)
coef_m <- coef(model_multiple)

cat(" SIMPLE LINEAR REGRESSION EQUATION:\n")
cat(sprintf("Salary = $%.2f + $%.2f * (years_experience)\n\n",
            coef_s["(Intercept)"], coef_s["years_experience"]))

cat(" MULTIPLE LINEAR REGRESSION EQUATION:\n")
cat(sprintf("Salary = $%.2f\n", coef_m["(Intercept)"]))
cat(sprintf("         + $%.2f * (years_experience)\n", coef_m["years_experience"]))
cat(sprintf("         %s $%.2f * (industryConsulting)\n", ifelse(coef_m["industryConsulting"] >= 0, "+", "-"), abs(coef_m["industryConsulting"])))
cat(sprintf("         %s $%.2f * (industryEducation)\n", ifelse(coef_m["industryEducation"] >= 0, "+", "-"), abs(coef_m["industryEducation"])))
cat(sprintf("         %s $%.2f * (industryEnergy)\n", ifelse(coef_m["industryEnergy"] >= 0, "+", "-"), abs(coef_m["industryEnergy"])))
cat(sprintf("         %s $%.2f * (industryFinance)\n", ifelse(coef_m["industryFinance"] >= 0, "+", "-"), abs(coef_m["industryFinance"])))
cat(sprintf("         %s $%.2f * (industryGovernment)\n", ifelse(coef_m["industryGovernment"] >= 0, "+", "-"), abs(coef_m["industryGovernment"])))
cat(sprintf("         %s $%.2f * (industryHealthcare)\n", ifelse(coef_m["industryHealthcare"] >= 0, "+", "-"), abs(coef_m["industryHealthcare"])))
cat(sprintf("         %s $%.2f * (industryManufacturing)\n", ifelse(coef_m["industryManufacturing"] >= 0, "+", "-"), abs(coef_m["industryManufacturing"])))
cat(sprintf("         %s $%.2f * (industryMedia)\n", ifelse(coef_m["industryMedia"] >= 0, "+", "-"), abs(coef_m["industryMedia"])))
cat(sprintf("         %s $%.2f * (industryRetail)\n", ifelse(coef_m["industryRetail"] >= 0, "+", "-"), abs(coef_m["industryRetail"])))
cat(sprintf("         %s $%.2f * (company_sizeS)\n", ifelse(coef_m["company_sizeS"] >= 0, "+", "-"), abs(coef_m["company_sizeS"])))
cat(sprintf("         %s $%.2f * (company_sizeL)\n", ifelse(coef_m["company_sizeL"] >= 0, "+", "-"), abs(coef_m["company_sizeL"])))
cat(sprintf("         %s $%.2f * (employment_typeContract)\n", ifelse(coef_m["employment_typeContract"] >= 0, "+", "-"), abs(coef_m["employment_typeContract"])))
cat(sprintf("         %s $%.2f * (employment_typeFreelance)\n", ifelse(coef_m["employment_typeFreelance"] >= 0, "+", "-"), abs(coef_m["employment_typeFreelance"])))
cat(sprintf("         %s $%.2f * (employment_typePart-time)\n", ifelse(coef_m["employment_typePart-time"] >= 0, "+", "-"), abs(coef_m["employment_typePart-time"])))
cat(sprintf("         %s $%.2f * (education_levelBootcamp)\n", ifelse(coef_m["education_levelBootcamp"] >= 0, "+", "-"), abs(coef_m["education_levelBootcamp"])))
cat(sprintf("         %s $%.2f * (education_levelMasters)\n", ifelse(coef_m["education_levelMasters"] >= 0, "+", "-"), abs(coef_m["education_levelMasters"])))
cat(sprintf("         %s $%.2f * (education_levelPhD)\n", ifelse(coef_m["education_levelPhD"] >= 0, "+", "-"), abs(coef_m["education_levelPhD"])))
cat(sprintf("         %s $%.2f * (education_levelSelf-taught)\n", ifelse(coef_m["education_levelSelf-taught"] >= 0, "+", "-"), abs(coef_m["education_levelSelf-taught"])))
cat(sprintf("         + $%.2f * (is_us_company)\n", coef_m["is_us_company"]))
cat(sprintf("         + $%.2f * (manages_people)\n\n", coef_m["manages_peopleTRUE"]))

cat(sprintf("[08 Comparison] R2: %.4f -> %.4f | RSE: $%.2f -> $%.2f | Nested ANOVA F = %.2f (p = %.2e)\n",
            summary_s$r.squared, summary_m$r.squared, summary_s$sigma, summary_m$sigma,
            nested_anova$F[2], nested_anova$`Pr(>F)`[2]))
