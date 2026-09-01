# Script: 03_eda.R
# Project: AI & Data Science Salary Analysis

df <- read.csv("data/processed/salary_clean.csv", stringsAsFactors = TRUE)

calc_stats <- function(x) {
  c(
    N = length(x),
    Mean = mean(x, na.rm = TRUE),
    Median = median(x, na.rm = TRUE),
    StdDev = sd(x, na.rm = TRUE),
    IQR = IQR(x, na.rm = TRUE),
    Min = min(x, na.rm = TRUE),
    Max = max(x, na.rm = TRUE),
    Q25 = quantile(x, 0.25, na.rm = TRUE),
    Q75 = quantile(x, 0.75, na.rm = TRUE)
  )
}

num_vars <- c("salary_usd", "years_experience", "weekly_hours", "team_size",
              "certifications_count", "ai_tools_hours_per_week", "job_satisfaction_score")

eda_num_list <- lapply(df[num_vars], calc_stats)
eda_num_df <- do.call(rbind, eda_num_list)
eda_num_df <- data.frame(Variable = rownames(eda_num_df), eda_num_df, row.names = NULL)
write.csv(eda_num_df, "results/eda_numerical_summary.csv", row.names = FALSE)

get_group_summary <- function(data, group_var) {
  res <- aggregate(salary_usd ~ get(group_var), data = data, function(y) {
    c(Count = length(y),
      Mean = round(mean(y), 2),
      Median = round(median(y), 2),
      StdDev = round(sd(y), 2),
      Q25 = round(quantile(y, 0.25), 2),
      Q75 = round(quantile(y, 0.75), 2))
  })
  res_mat <- res$salary_usd
  out <- data.frame(Group = res[, 1], res_mat, row.names = NULL)
  colnames(out)[1] <- group_var
  out
}

write.csv(get_group_summary(df, "experience_level"), "results/eda_salary_by_experience_level.csv", row.names = FALSE)
write.csv(get_group_summary(df, "industry"), "results/eda_salary_by_industry.csv", row.names = FALSE)
write.csv(get_group_summary(df, "company_size"), "results/eda_salary_by_company_size.csv", row.names = FALSE)
write.csv(get_group_summary(df, "education_level"), "results/eda_salary_by_education_level.csv", row.names = FALSE)
write.csv(get_group_summary(df, "is_us_company"), "results/eda_salary_by_us_company.csv", row.names = FALSE)
write.csv(get_group_summary(df, "manages_people"), "results/eda_salary_by_manages_people.csv", row.names = FALSE)

cat(sprintf("[03 EDA] Salary: Mean = $%.2f, Median = $%.2f | Experience: Mean = %.2f yrs, Median = %.2f yrs\n",
            mean(df$salary_usd), median(df$salary_usd), mean(df$years_experience), median(df$years_experience)))
