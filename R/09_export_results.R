# Script: 09_export_results.R
# Project: AI & Data Science Salary Analysis

expected_files <- c(
  "results/salary_clean.csv",
  "results/data_inspection_summary.csv",
  "results/eda_numerical_summary.csv",
  "results/eda_salary_by_experience_level.csv",
  "results/eda_salary_by_industry.csv",
  "results/eda_salary_by_company_size.csv",
  "results/eda_salary_by_education_level.csv",
  "results/eda_salary_by_us_company.csv",
  "results/eda_salary_by_manages_people.csv",
  "results/correlation_results.csv",
  "results/correlation_matrix.csv",
  "results/simple_model_summary.csv",
  "results/simple_model_fit.csv",
  "results/simple_model_residuals.csv",
  "results/diagnostics_summary.csv",
  "results/multiple_model_summary.csv",
  "results/multiple_model_fit.csv",
  "results/vif_results.csv",
  "results/multiple_model_residuals.csv",
  "results/model_comparison.csv",
  "results/anova_nested_comparison.csv"
)

audit_df <- data.frame(
  File = expected_files,
  Exists = file.exists(expected_files),
  Size_Bytes = sapply(expected_files, function(f) if (file.exists(f)) file.info(f)$size else 0),
  stringsAsFactors = FALSE
)

write.csv(audit_df, "results/export_manifest.csv", row.names = FALSE)

cat(sprintf("[09 Export Validation] Verified %d/%d analytical result files successfully in results/\n",
            sum(audit_df$Exists), length(expected_files)))
