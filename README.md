# AI & Data Science Job Salaries Analysis (2026)

**Data Analytics Term Project | Mechatronics Engineering**

---

## 1. Project Overview

This university-level Data Analytics term project investigates compensation determinants in the modern AI and Data Science labor market. Using the **"AI and Data Science Job Salaries 2026"** empirical dataset ($N = 5,000$ complete observations across 27 variables), the project rigorously implements the core statistical methods covered in the Data Analytics curriculum:

1. **Scatterplots & Bivariate Exploratory Analysis**
2. **Pearson Product-Moment & Spearman Rank Correlation**
3. **Simple Linear Regression Model Formulation**
4. **Assessment of Linear Regression Model Fit ($R^2$, Adjusted $R^2$, RSE)**
5. **Statistical Inference & Hypothesis Testing on Regression Coefficients ($\beta_1$)**
6. **Regression Diagnostics & Assumption Verification (Linearity, Homoscedasticity, Normality, Cook's Distance)**
7. **Multiple Linear Regression with Principled Variable Selection**
8. **Nested Model Comparison & Partial $F$-Tests (ANOVA)**

The project adheres to a strict dual-layer architecture:
- **R/RStudio Backend (`R/`)**: Serves as the authoritative source of truth for all statistical computations, hypothesis tests, confidence intervals, diagnostics, and modeling.
- **Python Visualization Layer (`python/`)**: Consumes verified statistical outputs exported by R to generate publication-grade, high-resolution visual figures (`figures/`).

---

## 2. Research Questions & Hypotheses

### Primary Research Question
> **"Is there a statistically significant linear relationship between years of professional experience and annual salary among AI and Data Science professionals?"**

- **Null Hypothesis ($H_0$):** $\beta_1 = 0$ (No linear association between years of experience and salary).
- **Alternative Hypothesis ($H_a$):** $\beta_1 \neq 0$ (A statistically significant linear association exists).
- **Significance Level:** $\alpha = 0.05$

### Secondary Research Question
> **"After controlling for industry, company size, employment type, education level, geographic market (US-based), and people management responsibilities, does years of professional experience remain a statistically significant predictor of salary?"**

---

## 3. Key Empirical Findings Summary

| Analytical Domain | Statistical Metric | Value / Estimate | $p$-value / Significance | Practical Interpretation |
|---|---|---|---|---|
| **Correlation** | Pearson's $r$ | **$+0.4663$** | $p = 2.26 \times 10^{-268}$ | Moderate positive linear relationship between experience and compensation. |
| **Correlation** | Spearman's $\rho$ | **$+0.4578$** | $p < 2.22 \times 10^{-16}$ | Confirms monotonic robustness against mild distributional skew. |
| **Simple OLS** | Baseline Intercept ($\hat{\beta}_0$) | **$\$53,831.25$** | $p < 2.22 \times 10^{-16}$ | Expected entry-level salary at 0 years experience ($95\%$ CI: $[\$51,452, \$56,211]$). |
| **Simple OLS** | Experience Slope ($\hat{\beta}_1$) | **$+\$5,355.11$** / year | $p = 2.26 \times 10^{-268}$ | Each additional year of experience is associated with an estimated $\$5,355$ salary increase ($95\%$ CI: $[\$5,073, \$5,637]$). |
| **Simple OLS Fit** | $R^2$ | **$0.2174$ ($21.74\%$)** | $F = 1,388.3$ ($df = 1, 4998$) | Experience alone accounts for approximately $21.7\%$ of total salary variance. |
| **Simple OLS Fit** | Residual Std Error (RSE) | **$\$48,987.52$** | — | Typical prediction error of simple univariate model. |
| **Multiple OLS** | Adjusted Experience Slope ($\hat{\beta}_1$) | **$+\$4,753.19$** / year | $p = 1.41 \times 10^{-255}$ | Experience remains highly significant after controlling for 6 covariates ($95\%$ CI: $[\$4,496, \$5,010]$). |
| **Multiple OLS** | US Company Premium ($\hat{\beta}_{\text{US}}$) | **$+\$66,950.41$** | $p < 2.22 \times 10^{-16}$ | Substantial geographic salary premium for US-based organizations. |
| **Multiple OLS** | Management Premium ($\hat{\beta}_{\text{mgr}}$) | **$+\$12,019.89$** | $p = 1.07 \times 10^{-23}$ | Independent salary boost associated with people management responsibility. |
| **Multiple OLS Fit** | $R^2$ / Adjusted $R^2$ | **$58.15\% \ / \ 57.98\%$** | $F = 329.42$ ($df = 21, 4978$) | Explanatory power nearly triples when structural job characteristics are incorporated. |
| **Multiple OLS Fit** | Residual Std Error (RSE) | **$\$35,893.46$** | — | Prediction error reduced by $\$13,094$ ($26.7\%$) relative to simple model. |
| **Model Comparison**| Partial $F$-Test (ANOVA) | $F = 216.59$ | $p < 2.20 \times 10^{-16}$ | Covariates collectively provide statistically significant explanatory improvement. |
| **Multicollinearity**| Max Predictor VIF | **$1.55$** (`years_experience`) | All VIFs $\ll 5.0$ | No damaging multicollinearity present among chosen predictors. |

---

## 4. Methodological Workflow & Script Architecture

```
DATA PIPELINE:
Raw CSV (data/raw/) 
   ──> R Cleaning & Transformation (R/01, 02) 
   ──> R Statistical Modeling & Diagnostics (R/03 - 08) 
   ──> Export Results Manifest (R/09 ──> results/*.csv) 
   ──> Python Publication Visualizations (python/visualizations.py ──> figures/*.png)
```

### R Script Breakdown (`R/`)
- `01_data_inspection.R`: Validates data dimensions, 0 missing values, 0 duplicate records, data types, and primary distribution summaries.
- `02_data_cleaning.R`: Establishes explicit factor levels (e.g., *Technology* industry reference, *Bachelors* education reference, *Full-time* employment reference), creates the `is_us_company` binary indicator, and exports clean datasets.
- `03_eda.R`: Computes descriptive statistics across all numerical features and breaks down salary across demographic and organizational subgroups.
- `04_correlation.R`: Computes Pearson's $r$, Spearman's $\rho$, $t$-tests, confidence intervals, and the full continuous correlation matrix.
- `05_simple_regression.R`: Formulates and fits the simple linear regression model ($\text{salary\_usd} = \beta_0 + \beta_1 \cdot \text{years\_experience} + \varepsilon$), tests $H_0: \beta_1 = 0$, and exports fit statistics.
- `06_regression_diagnostics.R`: Evaluates OLS assumptions (linearity, homoscedasticity, normality of residuals, Cook's distance cutoff $4/n$, leverage).
- `07_multiple_regression.R`: Fits the 7-predictor multiple linear regression model, evaluates individual $t$-tests, computes predictor VIFs, and extracts residual matrices.
- `08_model_comparison.R`: Conducts side-by-side performance evaluation (AIC, BIC, $R^2$, Adj $R^2$, RSE) and performs a formal nested Partial $F$-Test (ANOVA).
- `09_export_results.R`: Validates all 20 analytical CSV outputs in `results/`.

### Python Visualization Layer (`python/`)
- `python/visualizations.py`: Reads the R-generated CSV outputs and renders 8 publication-grade figures saved to `figures/`.

---

## 5. Visualizations Catalog (`figures/`)

| Figure | Filename | Description & Research Value |
|---|---|---|
| **1** | `01_salary_distribution.png` | Histogram + KDE showing salary distribution ($Mean = \$98,605$, $Median = \$90,572$, moderate right-skew $= 0.91$). |
| **2** | `02_experience_vs_salary_scatter.png` | Scatterplot of experience vs. salary overlaid with the OLS fitted line ($\hat{Y} = \$53,831 + \$5,355 \cdot X$, $r = 0.4663$, $R^2 = 21.74\%$). |
| **3** | `03_residuals_vs_fitted.png` | Residuals vs. fitted values diagnostic assessing linearity and variance spread across salary ranges. |
| **4** | `04_qq_plot.png` | Normal Q-Q plot comparing standardized residuals against theoretical normal quantiles. |
| **5** | `05_salary_by_experience_level.png` | Box plot displaying monotonic salary progression across seniority levels (Entry $\to$ Executive). |
| **6** | `06_salary_by_industry.png` | Ranked mean annual salary by industry sector with $95\%$ confidence interval error bars (Finance top at $\$111,842$; Education lowest at $\$73,756$). |
| **7** | `07_model_comparison.png` | Dual-panel bar chart comparing $R^2$/Adjusted $R^2$ gains ($21.7\% \to 58.0\%$) and RSE reduction ($\$48,988 \to \$35,893$). |
| **8** | `08_coefficient_plot.png` | Forest plot of all Multiple Regression coefficients with $95\%$ confidence interval whiskers indicating positive, negative, and non-significant predictors. |
| **9** | `09_correlation_matrix.png` | Triangular Pearson correlation matrix heatmap across continuous variables highlighting key associations and collinearity checks. |
| **10** | `10_simple_model_fit.png` | Dual-panel evaluation of the Simple Linear Regression model showing $R^2$/Adjusted $R^2$ variance breakdown ($21.74\%$ vs. $78.26\%$) and typical prediction error ($\text{RSE} = \$48,988$) vs. baseline standard deviation ($\sigma = \$55,369$). |

---

## 6. Directory Structure

```
kia-final/
├── data/
│   ├── raw/
│   │   └── ai_ds_job_salaries_2026.csv        # Original raw dataset (5,000 rows, 27 cols)
│   └── processed/
│       └── salary_clean.csv                   # Cleaned dataset with engineered variables
│
├── R/
│   ├── 01_data_inspection.R                   # Data dimension & integrity audit (silent)
│   ├── 02_data_cleaning.R                     # Type conversions & reference leveling (silent)
│   ├── 03_eda.R                               # Group-level descriptive analytics (silent)
│   ├── 04_correlation.R                       # Pearson & Spearman correlation tests (silent)
│   ├── 05_simple_regression.R                 # Simple linear regression model & CIs (silent)
│   ├── 06_regression_diagnostics.R            # Residual diagnostics & assumption tests (silent)
│   ├── 07_multiple_regression.R               # Multiple regression model & VIFs (silent)
│   ├── 08_model_comparison.R                  # Model comparison & Nested ANOVA F-test (silent)
│   └── 09_export_results.R                    # Results export validation manifest (silent)
│
├── python/
│   └── visualizations.py                      # Python publication figure generator (silent)
│
├── results/                                   # R-exported statistical CSVs (Source of Truth)
│   ├── salary_clean.csv
│   ├── data_inspection_summary.csv
│   ├── eda_numerical_summary.csv
│   ├── eda_salary_by_experience_level.csv
│   ├── eda_salary_by_industry.csv
│   ├── eda_salary_by_company_size.csv
│   ├── eda_salary_by_education_level.csv
│   ├── eda_salary_by_us_company.csv
│   ├── eda_salary_by_manages_people.csv
│   ├── correlation_results.csv
│   ├── correlation_matrix.csv
│   ├── simple_model_summary.csv
│   ├── simple_model_fit.csv
│   ├── simple_model_residuals.csv
│   ├── diagnostics_summary.csv
│   ├── multiple_model_summary.csv
│   ├── multiple_model_fit.csv
│   ├── vif_results.csv
│   ├── multiple_model_residuals.csv
│   ├── model_comparison.csv
│   ├── anova_nested_comparison.csv
│   └── export_manifest.csv
│
├── figures/                                   # High-resolution generated PNG figures
│   ├── 01_salary_distribution.png
│   ├── 02_experience_vs_salary_scatter.png
│   ├── 03_residuals_vs_fitted.png
│   ├── 04_qq_plot.png
│   ├── 05_salary_by_experience_level.png
│   ├── 06_salary_by_industry.png
│   ├── 07_model_comparison.png
│   ├── 08_coefficient_plot.png
│   ├── 09_correlation_matrix.png
│   └── 10_simple_model_fit.png
│
└── README.md                                  # Complete academic project documentation
```

---

## 7. Execution Instructions

### Prerequisites
- **R** (version $\ge 4.0$)
- **Python** (version $\ge 3.9$) with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`

### Step 1: Run the R Statistical Pipeline
Execute all numbered R scripts sequentially from the project root.

**Option A (Using Full Path on Windows PowerShell):**
```powershell
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/01_data_inspection.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/02_data_cleaning.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/03_eda.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/04_correlation.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/05_simple_regression.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/06_regression_diagnostics.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/07_multiple_regression.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/08_model_comparison.R
& "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" R/09_export_results.R
```

**Option B (Add R to Current Terminal Session PATH first):**
```powershell
$env:PATH += ";C:\Program Files\R\R-4.6.1\bin"
Rscript R/04_correlation.R
```

**Option C (Inside RStudio):**
Open any `.R` script inside RStudio and click **Source** (or press `Ctrl + Shift + Enter`).

### Step 2: Render Visualizations via Python
Run the visualization script to generate all 9 figures:

```powershell
python python/visualizations.py
```

---

## 8. Academic Notes on Inference vs. Causation

This project is based on observational cross-sectional labor data. All statistical results demonstrate **empirical associations** and **predictive relationships**, not direct causal effects:
- A statistically significant slope coefficient ($\hat{\beta}_1 = \$5,355$, $p < 0.001$) indicates that each additional year of experience is *associated with* an expected $\$5,355$ higher annual compensation in the observed labor market.
- It does not imply that acquiring an additional year of experience mechanically guarantees or causes an individual's salary to increase by that exact amount.
