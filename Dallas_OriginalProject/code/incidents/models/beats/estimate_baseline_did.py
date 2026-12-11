# Estimates the baseline Hispanic-by-post DiD models using the beat-quarter reported-incident panel.
# Uses beat-by-ethnicity and quarter fixed effects with standard errors clustered by beat.
# Saves regression results and a LaTeX table across offense categories.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

panel_file = os.path.join(data_folder, "dallas_police_incidents_beat_quarter_panel.csv")
results_file = os.path.join(output_folder, "baseline_did_results.csv")
latex_file = os.path.join(output_folder, "baseline_did_results_latex.txt")

os.makedirs(output_folder, exist_ok=True)

post_start = pd.to_datetime("2017-01-01")

outcomes = ["Serious", "Violent", "Property", "Low-level", "Non-criminal", "All"]

panel = pd.read_csv(panel_file, low_memory=False)

panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["beat"] = panel["beat"].astype(str)
panel["quarter"] = panel["quarter"].astype(str)
panel["eth_group"] = panel["eth_group"].astype(str)

panel["post"] = np.where(panel["quarter_date"] >= post_start, 1, 0)
panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["did"] = panel["hispanic"] * panel["post"]
panel["beat_eth_fe"] = panel["beat"] + "_" + panel["eth_group"]

results = []

for outcome in outcomes:
    df = panel[panel["outcome_group"] == outcome].copy()

    formula = "log_incident_count ~ did + C(beat_eth_fe) + C(quarter)"
    model = smf.ols(formula=formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["beat"]})

    coef = model.params["did"]
    se = model.bse["did"]
    t_stat = model.tvalues["did"]
    p_value = model.pvalues["did"]
    ci_low = coef - 1.96 * se
    ci_high = coef + 1.96 * se
    pct_change = 100 * (np.exp(coef) - 1)
    mean_outcome = df["log_incident_count"].mean()

    if p_value < 0.01:
        stars = "***"
    elif p_value < 0.05:
        stars = "**"
    elif p_value < 0.10:
        stars = "*"
    else:
        stars = ""

    results.append({
        "outcome": outcome,
        "coef": coef,
        "se": se,
        "stars": stars,
        "coef_with_stars": f"{coef:.3f}{stars}",
        "se_parentheses": f"({se:.3f})",
        "t_stat": t_stat,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "approx_percent_change": pct_change,
        "mean_outcome": mean_outcome,
        "n": int(model.nobs),
        "clusters": df["beat"].nunique(),
        "r_squared": model.rsquared
    })

results_df = pd.DataFrame(results)
results_df.to_csv(results_file, index=False)

print()
print("Baseline DiD results:")
print(results_df[["outcome", "coef_with_stars", "se_parentheses", "approx_percent_change", "mean_outcome", "n", "clusters", "r_squared"]].to_string(index=False))


# =============================================================================
# TABLE 1: ALL OUTCOMES
# =============================================================================

def get_result(outcome):
    return results_df.loc[results_df["outcome"] == outcome].iloc[0]

serious = get_result("Serious")
violent = get_result("Violent")
property_crime = get_result("Property")
low_level = get_result("Low-level")
noncriminal = get_result("Non-criminal")
all_crime = get_result("All")

latex_all = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Baseline Difference-in-Differences Estimates}}
\label{{tab:baseline_did_all}}
\begin{{threeparttable}}
\small
\begin{{tabular}}{{lcccccc}}
\toprule
& (1) & (2) & (3) & (4) & (5) & (6) \\
& Serious & Violent & Property & Low-Level & Non-Criminal & All \\
\midrule
Hispanic $\times$ Post
& {serious['coef_with_stars']}
& {violent['coef_with_stars']}
& {property_crime['coef_with_stars']}
& {low_level['coef_with_stars']}
& {noncriminal['coef_with_stars']}
& {all_crime['coef_with_stars']} \\
& {serious['se_parentheses']}
& {violent['se_parentheses']}
& {property_crime['se_parentheses']}
& {low_level['se_parentheses']}
& {noncriminal['se_parentheses']}
& {all_crime['se_parentheses']} \\
\midrule
Approx. pct. change
& {serious['approx_percent_change']:.2f}
& {violent['approx_percent_change']:.2f}
& {property_crime['approx_percent_change']:.2f}
& {low_level['approx_percent_change']:.2f}
& {noncriminal['approx_percent_change']:.2f}
& {all_crime['approx_percent_change']:.2f} \\
Mean of outcome
& {serious['mean_outcome']:.2f}
& {violent['mean_outcome']:.2f}
& {property_crime['mean_outcome']:.2f}
& {low_level['mean_outcome']:.2f}
& {noncriminal['mean_outcome']:.2f}
& {all_crime['mean_outcome']:.2f} \\
Observations
& {int(serious['n']):,}
& {int(violent['n']):,}
& {int(property_crime['n']):,}
& {int(low_level['n']):,}
& {int(noncriminal['n']):,}
& {int(all_crime['n']):,} \\
Beat clusters
& {int(serious['clusters']):,}
& {int(violent['clusters']):,}
& {int(property_crime['clusters']):,}
& {int(low_level['clusters']):,}
& {int(noncriminal['clusters']):,}
& {int(all_crime['clusters']):,} \\
Beat $\times$ ethnicity FE & Yes & Yes & Yes & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes & Yes & Yes & Yes \\
$R^2$
& {serious['r_squared']:.3f}
& {violent['r_squared']:.3f}
& {property_crime['r_squared']:.3f}
& {low_level['r_squared']:.3f}
& {noncriminal['r_squared']:.3f}
& {all_crime['r_squared']:.3f} \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} Each column reports a separate beat-quarter-level difference-in-differences regression. The dependent variable is $\ln(1+\text{{incident count}})$. The coefficient of interest is on Hispanic $\times$ Post, where Post equals one beginning in 2017Q1. All specifications include beat-by-ethnicity and quarter fixed effects. Standard errors, clustered by police beat, are reported in parentheses. Approximate percentage changes are calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""


# =============================================================================
# TABLE 2: SERIOUS CRIMES ONLY
# =============================================================================

latex_serious = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Baseline Difference-in-Differences Estimate for Serious Crimes}}
\label{{tab:baseline_did_serious}}
\begin{{threeparttable}}
\begin{{tabular}}{{lc}}
\toprule
& $\ln(1+\text{{Serious incidents}})$ \\
& (1) \\
\midrule
Hispanic $\times$ Post & {serious['coef_with_stars']} \\
& {serious['se_parentheses']} \\
\midrule
Approx. pct. change & {serious['approx_percent_change']:.2f} \\
Mean of outcome & {serious['mean_outcome']:.2f} \\
Observations & {int(serious['n']):,} \\
Beat clusters & {int(serious['clusters']):,} \\
Beat $\times$ ethnicity FE & Yes \\
Quarter FE & Yes \\
$R^2$ & {serious['r_squared']:.3f} \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The dependent variable is $\ln(1+\text{{Serious incidents}})$ at the beat-by-ethnicity-by-quarter level. The coefficient of interest is on Hispanic $\times$ Post, where Post equals one beginning in 2017Q1. The specification includes beat-by-ethnicity and quarter fixed effects. Standard errors, clustered by police beat, are reported in parentheses. The approximate percentage change is calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""


# =============================================================================
# PRINT AND SAVE LATEX
# =============================================================================

print()
print("=" * 100)
print("LATEX TABLE 1: ALL OFFENSE TYPES")
print("=" * 100)
print(latex_all)

print()
print("=" * 100)
print("LATEX TABLE 2: SERIOUS CRIMES ONLY")
print("=" * 100)
print(latex_serious)

with open(latex_file, "w", encoding="utf-8") as f:
    f.write(latex_all)
    f.write("\n\n")
    f.write(latex_serious)

print()
print("Saved CSV:")
print(results_file)

print()
print("Saved LaTeX tables:")
print(latex_file)

print()
print("Done.")