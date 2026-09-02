import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 15
plt.rcParams['figure.titleweight'] = 'bold'

PRIMARY_COLOR = '#1f77b4'
ACCENT_COLOR = '#d62728'
SECONDARY_COLOR = '#2ca02c'
BG_ACCENT = '#f8f9fa'

os.makedirs('figures', exist_ok=True)

df_clean = pd.read_csv('results/salary_clean.csv')
simple_summary = pd.read_csv('results/simple_model_summary.csv')
simple_fit = pd.read_csv('results/simple_model_fit.csv')
simple_res = pd.read_csv('results/simple_model_residuals.csv')
multiple_summary = pd.read_csv('results/multiple_model_summary.csv')
multiple_fit = pd.read_csv('results/multiple_model_fit.csv')
corr_results = pd.read_csv('results/correlation_results.csv')
corr_matrix_df = pd.read_csv('results/correlation_matrix.csv')

# 1. Salary Distribution
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
sns.histplot(
    data=df_clean,
    x='salary_usd',
    kde=True,
    color=PRIMARY_COLOR,
    bins=40,
    edgecolor='white',
    alpha=0.65,
    line_kws={'linewidth': 2.5, 'color': '#0d47a1'},
    ax=ax
)
mean_sal = df_clean['salary_usd'].mean()
median_sal = df_clean['salary_usd'].median()
ax.axvline(mean_sal, color=ACCENT_COLOR, linestyle='--', linewidth=2, label=f'Mean: ${mean_sal:,.0f}')
ax.axvline(median_sal, color=SECONDARY_COLOR, linestyle='-', linewidth=2, label=f'Median: ${median_sal:,.0f}')
ax.set_title('Figure 1: Distribution of Annual Salaries (USD) in AI & Data Science (2026)', pad=15)
ax.set_xlabel('Annual Salary (USD)')
ax.set_ylabel('Frequency (Count)')
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95)
ax.annotate(
    f'Skewness: 0.91 (Moderate Right-Skew)\nIQR: ${df_clean["salary_usd"].quantile(0.75) - df_clean["salary_usd"].quantile(0.25):,.0f}\nN = {len(df_clean):,}',
    xy=(0.70, 0.65), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.6', fc=BG_ACCENT, ec='#cccccc', lw=1),
    fontsize=10
)
plt.tight_layout()
plt.savefig('figures/01_salary_distribution.png', bbox_inches='tight')
plt.close()

# 2. Scatterplot: Years of Experience vs Salary
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
b0 = simple_summary.loc[simple_summary['Term'] == '(Intercept)', 'Estimate'].values[0]
b1 = simple_summary.loc[simple_summary['Term'] == 'years_experience', 'Estimate'].values[0]
r_val = corr_results.loc[corr_results['Method'] == 'Pearson', 'Estimate'].values[0]
r2_val = simple_fit['R_Squared'].values[0]

ax.scatter(
    df_clean['years_experience'],
    df_clean['salary_usd'],
    alpha=0.25,
    color='#34495e',
    edgecolors='none',
    s=25,
    label='Observed Job Records'
)
x_vals = np.linspace(df_clean['years_experience'].min(), df_clean['years_experience'].max(), 200)
y_vals = b0 + b1 * x_vals
ax.plot(x_vals, y_vals, color=ACCENT_COLOR, linewidth=3, label=f'OLS Fit: Salary = ${b0:,.0f} + ${b1:,.0f} × Exp')
ax.set_title('Figure 2: Scatterplot of Years of Experience vs. Salary with OLS Regression Line', pad=15)
ax.set_xlabel('Years of Professional Experience')
ax.set_ylabel('Annual Salary (USD)')
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
stats_text = (
    f"Pearson's r = {r_val:.4f} (p < 0.001)\n"
    f"R² = {r2_val:.4f} ({r2_val*100:.2f}% var explained)\n"
    f"Slope (β̂₁) = ${b1:,.2f} / year\n"
    f"95% CI: [${simple_summary.loc[simple_summary['Term'] == 'years_experience', 'CI_Lower_95'].values[0]:,.2f}, "
    f"${simple_summary.loc[simple_summary['Term'] == 'years_experience', 'CI_Upper_95'].values[0]:,.2f}]"
)
ax.annotate(
    stats_text,
    xy=(0.04, 0.72), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.7', fc='white', ec=ACCENT_COLOR, lw=1.5),
    fontsize=10.5
)
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95)
plt.tight_layout()
plt.savefig('figures/02_experience_vs_salary_scatter.png', bbox_inches='tight')
plt.close()

# 3. Residuals vs Fitted
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
ax.scatter(
    simple_res['fitted'],
    simple_res['residual'],
    alpha=0.25,
    color='#2980b9',
    edgecolors='none',
    s=25
)
ax.axhline(0, color=ACCENT_COLOR, linestyle='--', linewidth=2, label='Zero Residual Reference Line (e = 0)')
poly_fit = np.poly1d(np.polyfit(simple_res['fitted'], simple_res['residual'], deg=2))
x_grid = np.linspace(simple_res['fitted'].min(), simple_res['fitted'].max(), 100)
ax.plot(x_grid, poly_fit(x_grid), color='#e67e22', linewidth=2.5, label='Residual Trend Guide')
ax.set_title('Figure 3: Residuals vs. Fitted Values (Simple Regression Diagnostic)', pad=15)
ax.set_xlabel('Fitted Values: Predicted Salary (USD)')
ax.set_ylabel('Residuals: Observed − Predicted (USD)')
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
ax.annotate(
    "Diagnostic Notes:\n"
    "• Residuals center evenly around zero (Linearity supported)\n"
    "• Slight widening spread at higher fitted values (Mild heteroscedasticity)\n"
    "• No extreme non-linear curvature detected",
    xy=(0.03, 0.05), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.6', fc=BG_ACCENT, ec='#bdc3c7', lw=1),
    fontsize=10
)
ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95)
plt.tight_layout()
plt.savefig('figures/03_residuals_vs_fitted.png', bbox_inches='tight')
plt.close()

# 4. Normal Q-Q Plot
fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
std_res = simple_res['std_residual'].dropna()
(osm, osr), (slope, intercept, r) = stats.probplot(std_res, dist="norm")
ax.scatter(osm, osr, alpha=0.35, color='#16a085', s=20, label='Residual Quantiles')
ax.plot(osm, slope * np.array(osm) + intercept, color=ACCENT_COLOR, linewidth=2.5, label='Theoretical Normal Line')
ax.set_title('Figure 4: Normal Q-Q Plot of Standardized Residuals', pad=15)
ax.set_xlabel('Theoretical Standard Normal Quantiles')
ax.set_ylabel('Sample Standardized Residuals')
ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.95)
ax.annotate(
    "Normality Assessment:\n"
    "• Bulk of residuals closely tracks theoretical line\n"
    "• Moderate divergence in upper tail reflects right-skewed salaries\n"
    "• Central Limit Theorem ensures valid inference (N = 5,000)",
    xy=(0.35, 0.06), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.6', fc=BG_ACCENT, ec='#bdc3c7', lw=1),
    fontsize=9.5
)
plt.tight_layout()
plt.savefig('figures/04_qq_plot.png', bbox_inches='tight')
plt.close()

# 5. Salary by Experience Level
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
order_levels = ['Entry', 'Mid', 'Senior', 'Lead', 'Executive']
palette = ['#4575b4', '#74add1', '#fee090', '#f46d43', '#d73027']
sns.boxplot(
    data=df_clean,
    x='experience_level',
    y='salary_usd',
    hue='experience_level',
    legend=False,
    order=order_levels,
    palette=palette,
    showmeans=True,
    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 7},
    boxprops=dict(alpha=0.85),
    ax=ax
)
ax.set_title('Figure 5: Salary Progression Across Experience Levels', pad=15)
ax.set_xlabel('Professional Experience Level')
ax.set_ylabel('Annual Salary (USD)')
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
for i, level in enumerate(order_levels):
    sub = df_clean[df_clean['experience_level'] == level]
    med = sub['salary_usd'].median()
    count = len(sub)
    ax.text(i, med + 5000, f"Med: ${med:,.0f}\n(n={count:,})",
            horizontalalignment='center', fontsize=9, fontweight='bold', color='#1a1a1a',
            bbox=dict(boxstyle='square,pad=0.2', fc='white', alpha=0.7, ec='none'))
ax.annotate("◆ White diamond indicates group mean", xy=(0.02, 0.94), xycoords='axes fraction',
            fontsize=10, fontstyle='italic', bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='#ccc'))
plt.tight_layout()
plt.savefig('figures/05_salary_by_experience_level.png', bbox_inches='tight')
plt.close()

# 6. Mean Salary by Industry
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
ind_summary = df_clean.groupby('industry')['salary_usd'].agg(['mean', 'std', 'count']).reset_index()
ind_summary['se'] = ind_summary['std'] / np.sqrt(ind_summary['count'])
ind_summary['ci95'] = ind_summary['se'] * 1.96
ind_summary = ind_summary.sort_values(by='mean', ascending=True)

bars = ax.barh(
    ind_summary['industry'],
    ind_summary['mean'],
    xerr=ind_summary['ci95'],
    color='#2c3e50',
    edgecolor='none',
    alpha=0.85,
    capsize=4,
    error_kw={'ecolor': ACCENT_COLOR, 'linewidth': 1.8}
)
for i, row in ind_summary.reset_index().iterrows():
    if row['industry'] == 'Finance':
        bars[i].set_color('#27ae60')
    elif row['industry'] == 'Technology':
        bars[i].set_color(PRIMARY_COLOR)

ax.set_title('Figure 6: Mean Annual Salary by Industry (with 95% Confidence Intervals)', pad=15)
ax.set_xlabel('Mean Annual Salary (USD)')
ax.set_ylabel('Industry Sector')
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
for bar in bars:
    w = bar.get_width()
    ax.text(w / 2, bar.get_y() + bar.get_height() / 2, f"${w:,.0f}",
            ha='center', va='center', color='white', fontweight='bold', fontsize=10)
ax.annotate(
    "Color Legend:\n■ Finance (Highest Mean)\n■ Technology (Model Reference)\n■ Other Sectors",
    xy=(0.68, 0.12), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.5', fc=BG_ACCENT, ec='#cccccc'),
    fontsize=9.5
)
plt.tight_layout()
plt.savefig('figures/06_salary_by_industry.png', bbox_inches='tight')
plt.close()

# 7. Model Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.8), dpi=300)
models = ['Simple Linear Regression\n(Experience Only)', 'Multiple Linear Regression\n(7 Predictors, 21 Params)']
r2_vals = [simple_fit['R_Squared'].values[0] * 100, multiple_fit['R_Squared'].values[0] * 100]
adj_r2_vals = [simple_fit['Adj_R_Squared'].values[0] * 100, multiple_fit['Adj_R_Squared'].values[0] * 100]
rse_vals = [simple_fit['RSE'].values[0], multiple_fit['RSE'].values[0]]
x = np.arange(len(models))
width = 0.35

rects1 = ax1.bar(x - width/2, r2_vals, width, label='R² (%)', color='#3498db', edgecolor='none')
rects2 = ax1.bar(x + width/2, adj_r2_vals, width, label='Adjusted R² (%)', color='#2980b9', edgecolor='none')
ax1.set_title('Explanatory Power: R² & Adjusted R²', pad=12)
ax1.set_ylabel('Percentage of Variance Explained (%)')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10)
ax1.set_ylim(0, 75)
ax1.legend(loc='upper left', frameon=True)
for rect in rects1 + rects2:
    h = rect.get_height()
    ax1.annotate(f'{h:.2f}%',
                 xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontweight='bold', fontsize=10)

bars_rse = ax2.bar(models, rse_vals, color=['#e74c3c', '#2ecc71'], width=0.5, edgecolor='none')
ax2.set_title('Typical Prediction Error: Residual Standard Error (RSE)', pad=12)
ax2.set_ylabel('RSE (USD)')
ax2.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, loc: f"${int(v):,}"))
ax2.set_ylim(0, 60000)
for bar in bars_rse:
    h = bar.get_height()
    ax2.annotate(f'${h:,.0f}',
                 xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontweight='bold', fontsize=10)
ax2.annotate(
    "Partial F-Test (Nested ANOVA):\nF = 216.59 (df = 20, 4978)\np < 2.2e-16 (Statistically Significant)",
    xy=(0.05, 0.75), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.5', fc=BG_ACCENT, ec='#cccccc'),
    fontsize=9.5
)
fig.suptitle('Figure 7: Performance & Fit Comparison Between Simple and Multiple Models', y=0.98, fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig('figures/07_model_comparison.png', bbox_inches='tight')
plt.close()

# 8. Forest Plot of Multiple Regression Coefficients
fig, ax = plt.subplots(figsize=(11, 8.5), dpi=300)
coef_sub = multiple_summary[multiple_summary['Term'] != '(Intercept)'].copy()
term_labels = {
    'years_experience': 'Years of Experience (per yr)',
    'industryConsulting': 'Industry: Consulting (vs Tech)',
    'industryEducation': 'Industry: Education (vs Tech)',
    'industryEnergy': 'Industry: Energy (vs Tech)',
    'industryFinance': 'Industry: Finance (vs Tech)',
    'industryGovernment': 'Industry: Government (vs Tech)',
    'industryHealthcare': 'Industry: Healthcare (vs Tech)',
    'industryManufacturing': 'Industry: Manufacturing (vs Tech)',
    'industryMedia': 'Industry: Media (vs Tech)',
    'industryRetail': 'Industry: Retail (vs Tech)',
    'company_sizeS': 'Company Size: Small (vs Med)',
    'company_sizeL': 'Company Size: Large (vs Med)',
    'employment_typeContract': 'Employment: Contract (vs Full-time)',
    'employment_typeFreelance': 'Employment: Freelance (vs Full-time)',
    'employment_typePart-time': 'Employment: Part-time (vs Full-time)',
    'education_levelBootcamp': 'Education: Bootcamp (vs Bachelors)',
    'education_levelMasters': 'Education: Masters (vs Bachelors)',
    'education_levelPhD': 'Education: PhD (vs Bachelors)',
    'education_levelSelf-taught': 'Education: Self-taught (vs Bachelors)',
    'is_us_company': 'US-Based Company (vs Non-US)',
    'manages_peopleTRUE': 'Manages People: Yes (vs No)'
}
coef_sub['Label'] = coef_sub['Term'].map(term_labels).fillna(coef_sub['Term'])
coef_sub = coef_sub.sort_values(by='Estimate', ascending=True).reset_index(drop=True)
y_positions = np.arange(len(coef_sub))

point_colors = []
for _, row in coef_sub.iterrows():
    if row['p_value'] < 0.05:
        point_colors.append('#27ae60' if row['Estimate'] > 0 else '#c0392b')
    else:
        point_colors.append('#95a5a6')

ax.axvline(0, color='#34495e', linestyle='--', linewidth=1.5, alpha=0.8)
x_err = [
    coef_sub['Estimate'] - coef_sub['CI_Lower_95'],
    coef_sub['CI_Upper_95'] - coef_sub['Estimate']
]
ax.errorbar(
    coef_sub['Estimate'],
    y_positions,
    xerr=x_err,
    fmt='none',
    ecolor='#7f8c8d',
    elinewidth=1.8,
    capsize=3,
    alpha=0.9
)
ax.scatter(coef_sub['Estimate'], y_positions, c=point_colors, s=55, zorder=3)
ax.set_yticks(y_positions)
ax.set_yticklabels(coef_sub['Label'], fontsize=9.5)
ax.set_xlabel('Estimated Change in Annual Salary (USD, β̂ⱼ with 95% CI)')
ax.set_title('Figure 8: Multiple Linear Regression Coefficients (Forest Plot with 95% CI)', pad=15)
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))

legend_elements = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#27ae60', markersize=8, label='Significant Positive (p < 0.05)'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#c0392b', markersize=8, label='Significant Negative (p < 0.05)'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#95a5a6', markersize=8, label='Not Significant (p ≥ 0.05)')
]
ax.legend(handles=legend_elements, loc='lower right', frameon=True, facecolor='white', framealpha=0.95)
plt.tight_layout()
plt.savefig('figures/08_coefficient_plot.png', bbox_inches='tight')
plt.close()

# 9. Correlation Matrix Heatmap
fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
mat_data = corr_matrix_df.set_index('Variable')

pretty_labels = {
    'years_experience': 'Years Experience',
    'team_size': 'Team Size',
    'certifications_count': 'Certifications',
    'weekly_hours': 'Weekly Hours',
    'ai_tools_hours_per_week': 'AI Tools (hrs/wk)',
    'salary_usd': 'Salary (USD)',
    'equity_offered_pct': 'Equity Offered (%)',
    'bonus_pct': 'Bonus (%)',
    'job_satisfaction_score': 'Job Satisfaction',
    'interviews_to_offer': 'Interviews to Offer',
    'upskilling_hours_per_month': 'Upskilling (hrs/mo)',
    'fears_ai_automation_score': 'Fears AI Score'
}

mat_data.index = [pretty_labels.get(c, c) for c in mat_data.index]
mat_data.columns = [pretty_labels.get(c, c) for c in mat_data.columns]

mask = np.triu(np.ones_like(mat_data, dtype=bool), k=1)
cmap = sns.diverging_palette(220, 20, as_cmap=True)

sns.heatmap(
    mat_data,
    mask=mask,
    cmap=cmap,
    vmax=1.0,
    vmin=-1.0,
    center=0,
    annot=True,
    fmt=".2f",
    square=True,
    linewidths=0.7,
    cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
    annot_kws={"size": 8.5, "weight": "bold"},
    ax=ax
)

ax.set_title('Figure 9: Pairwise Pearson Correlation Matrix (Continuous Variables)', pad=15)
plt.xticks(rotation=45, ha='right', fontsize=9.5)
plt.yticks(rotation=0, fontsize=9.5)
plt.tight_layout()
plt.savefig('figures/09_correlation_matrix.png', bbox_inches='tight')
plt.close()

# 10. Simple Linear Regression Fit & Prediction Error Summary
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.8), dpi=300)

r2_simple = simple_fit['R_Squared'].values[0] * 100
adj_r2_simple = simple_fit['Adj_R_Squared'].values[0] * 100
unexplained_var = 100.0 - r2_simple

rse_simple = simple_fit['RSE'].values[0]
sd_salary = df_clean['salary_usd'].std()

# Panel 1: Explanatory Power (R², Adj R², and Total Variance breakdown)
categories_p1 = ['R² (Variance Explained)', 'Adjusted R²', 'Unexplained Variance']
values_p1 = [r2_simple, adj_r2_simple, unexplained_var]
colors_p1 = ['#2980b9', '#3498db', '#bdc3c7']

bars1 = ax1.bar(categories_p1, values_p1, color=colors_p1, width=0.55, edgecolor='white', linewidth=1.2)
ax1.set_title('Explanatory Power of Simple Model\n(salary_usd ~ years_experience)', pad=12)
ax1.set_ylabel('Percentage of Salary Variance (%)')
ax1.set_ylim(0, 100)

for bar in bars1:
    h = bar.get_height()
    ax1.annotate(f'{h:.2f}%',
                 xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontweight='bold', fontsize=10.5)

ax1.annotate(
    "Key Takeaway:\nYears of experience alone accounts for\n21.74% of salary variation, leaving 78.26%\nto other factors (industry, education, etc.).",
    xy=(0.05, 0.48), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.5', fc=BG_ACCENT, ec='#cccccc'),
    fontsize=9.5
)

# Panel 2: Typical Prediction Error (RSE vs Baseline Std Dev)
categories_p2 = ['Baseline Salary Std Dev (σ)', 'Residual Std Error (RSE)']
values_p2 = [sd_salary, rse_simple]
colors_p2 = ['#95a5a6', '#e74c3c']

bars2 = ax2.bar(categories_p2, values_p2, color=colors_p2, width=0.48, edgecolor='white', linewidth=1.2)
ax2.set_title('Typical Prediction Error (RSE)\nvs. Baseline Standard Deviation', pad=12)
ax2.set_ylabel('Amount (USD)')
ax2.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, loc: f"${int(v):,}"))
ax2.set_ylim(0, 68000)

for bar in bars2:
    h = bar.get_height()
    ax2.annotate(f'${h:,.0f}',
                 xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontweight='bold', fontsize=10.5)

pct_error_reduction = ((sd_salary - rse_simple) / sd_salary) * 100
ax2.annotate(
    f"Model Error Assessment:\n"
    f"• Typical Prediction Error (RSE): ${rse_simple:,.2f}\n"
    f"• Baseline Standard Dev (σ): ${sd_salary:,.2f}\n"
    f"• Standard Error Reduction: {pct_error_reduction:.1f}%\n"
    f"• ANOVA F(1, 4998) = {simple_fit['F_Statistic'].values[0]:,.2f} (p < 0.001)",
    xy=(0.05, 0.44), xycoords='axes fraction',
    bbox=dict(boxstyle='round,pad=0.5', fc=BG_ACCENT, ec='#cccccc'),
    fontsize=9.5
)

fig.suptitle('Figure 10: Simple Linear Regression Fit & Prediction Error Assessment', y=0.98, fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig('figures/10_simple_model_fit.png', bbox_inches='tight')
plt.close()
