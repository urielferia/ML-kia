# Script: 02_data_cleaning.R
# Project: AI & Data Science Salary Analysis

raw_df <- read.csv("data/raw/ai_ds_job_salaries_2026.csv", stringsAsFactors = FALSE)

raw_df$is_us_company <- ifelse(raw_df$company_location == "US", 1, 0)

raw_df$industry <- factor(raw_df$industry)
raw_df$industry <- relevel(raw_df$industry, ref = "Technology")

raw_df$company_size <- factor(raw_df$company_size, levels = c("M", "S", "L"))

raw_df$employment_type <- factor(raw_df$employment_type)
raw_df$employment_type <- relevel(raw_df$employment_type, ref = "Full-time")

raw_df$education_level <- factor(raw_df$education_level)
raw_df$education_level <- relevel(raw_df$education_level, ref = "Bachelors")

raw_df$manages_people <- as.logical(raw_df$manages_people)
raw_df$has_ml_in_title <- as.logical(raw_df$has_ml_in_title)
raw_df$uses_ai_tools_daily <- as.logical(raw_df$uses_ai_tools_daily)
raw_df$switched_jobs_last_year <- as.logical(raw_df$switched_jobs_last_year)

if (!dir.exists("data/processed")) dir.create("data/processed", recursive = TRUE)
if (!dir.exists("results")) dir.create("results", recursive = TRUE)

write.csv(raw_df, "data/processed/salary_clean.csv", row.names = FALSE)
write.csv(raw_df, "results/salary_clean.csv", row.names = FALSE)

cat(sprintf("[02 Cleaning] Clean dataset saved: %s rows | Reference levels set | US company indicator created\n",
            format(nrow(raw_df), big.mark = ",")))
