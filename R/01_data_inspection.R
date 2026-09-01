# Script: 01_data_inspection.R
# Project: AI & Data Science Salary Analysis

if (!file.exists("data/raw/ai_ds_job_salaries_2026.csv")) {
  stop("Raw data file not found. Ensure working directory is set to project root.")
}

raw_df <- read.csv("data/raw/ai_ds_job_salaries_2026.csv", stringsAsFactors = FALSE)

col_info <- data.frame(
  Index = seq_along(names(raw_df)),
  Column = names(raw_df),
  Class = sapply(raw_df, class),
  Unique_Values = sapply(raw_df, function(x) length(unique(x))),
  Missing_Count = sapply(raw_df, function(x) sum(is.na(x))),
  stringsAsFactors = FALSE
)

if (!dir.exists("results")) dir.create("results", recursive = TRUE)
write.csv(col_info, "results/data_inspection_summary.csv", row.names = FALSE)

cat(sprintf("[01 Inspection] Observations: %s | Variables: %d | Missing: %d | Duplicates: %d\n",
            format(nrow(raw_df), big.mark = ","), ncol(raw_df), sum(col_info$Missing_Count), sum(duplicated(raw_df))))
