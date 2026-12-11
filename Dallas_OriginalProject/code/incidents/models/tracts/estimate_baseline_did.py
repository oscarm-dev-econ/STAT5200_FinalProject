# Estimates Hispanic-by-post DiD regressions on the census-tract quarterly incident panel.
# Uses tract-by-ethnicity and quarter fixed effects, with standard errors clustered by tract.
# Applies the treatment-date setting specified in this script and prints the resulting LaTeX tables.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

outcomes_to_run = ["All", "Serious", "Violent", "Property", "Low-level", "Non-criminal"]

print("Reading tract-quarter panel...")
panel = pd.read_csv(panel_file, low_memory=False)

panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["tract_geoid"] = panel["tract_geoid"].astype(str)
panel["eth_group"] = panel["eth_group"].astype(str)
panel["outcome_group"] = panel["outcome_group"].astype(str)

panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["post"] = np.where(panel["quarter_date"] >= pd.to_datetime("2018-04-01"), 1, 0) #2017-01-01
panel["did"] = panel["hispanic"] * panel["post"]

panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

results_rows = []

for outcome in outcomes_to_run:
    print()
    print("=" * 80)
    print("Running outcome:", outcome)
    print("=" * 80)

    df = panel[panel["outcome_group"] == outcome].copy()

    df = df[
        df["log_incident_count"].notna()
        & df["did"].notna()
        & df["tract_eth_fe"].notna()
        & df["quarter"].notna()
        & df["tract_geoid"].notna()
    ].copy()

    formula = "log_incident_count ~ did + C(tract_eth_fe) + C(quarter)"

    model = smf.ols(formula=formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["tract_geoid"]}
    )

    coef = model.params["did"]
    se = model.bse["did"]
    pval = model.pvalues["did"]
    n = int(model.nobs)
    clusters = df["tract_geoid"].nunique()
    r2 = model.rsquared
    approx_pct = 100 * (np.exp(coef) - 1)

    if pval < 0.01:
        stars = "***"
    elif pval < 0.05:
        stars = "**"
    elif pval < 0.10:
        stars = "*"
    else:
        stars = ""

    results_rows.append({
        "outcome": outcome,
        "coef": coef,
        "coef_with_stars": f"{coef:.3f}{stars}",
        "se": se,
        "se_parentheses": f"({se:.3f})",
        "p_value": pval,
        "approx_percent_change": approx_pct,
        "n": n,
        "clusters": clusters,
        "r_squared": r2
    })

    print(model.summary().tables[1])
    print()
    print("Main coefficient:")
    print("coef:", f"{coef:.6f}")
    print("se:", f"{se:.6f}")
    print("p-value:", f"{pval:.6f}")
    print("approx percent change:", f"{approx_pct:.3f}")
    print("n:", n)
    print("clusters:", clusters)
    print("r-squared:", f"{r2:.6f}")

results = pd.DataFrame(results_rows)

print()
print("=" * 80)
print("SUMMARY RESULTS")
print("=" * 80)
print(results[[
    "outcome",
    "coef_with_stars",
    "se_parentheses",
    "approx_percent_change",
    "n",
    "clusters",
    "r_squared"
]].to_string(index=False))

def get_result(outcome):
    row = results[results["outcome"] == outcome].iloc[0]
    return row

all_row = get_result("All")
violent_row = get_result("Violent")
property_row = get_result("Property")

print()
print("=" * 80)
print("LATEX TABLE CODE: MAIN THREE OUTCOMES")
print("=" * 80)

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Effect of Trump-Era Enforcement on Hispanic Police Reporting: Census Tract Panel}}
\label{{tab:main_did_results_tract}}
\begin{{threeparttable}}
\begin{{tabular}}{{lccc}}
\toprule
 & (1) & (2) & (3) \\
 & All & Violent & Property \\
\midrule
$Hispanic \times TrumpEra$ & {all_row["coef_with_stars"]} & {violent_row["coef_with_stars"]} & {property_row["coef_with_stars"]} \\
 & {all_row["se_parentheses"]} & {violent_row["se_parentheses"]} & {property_row["se_parentheses"]} \\
\addlinespace
Approx. pct. change & {all_row["approx_percent_change"]:.2f} & {violent_row["approx_percent_change"]:.2f} & {property_row["approx_percent_change"]:.2f} \\
\midrule
Observations & {all_row["n"]:,} & {violent_row["n"]:,} & {property_row["n"]:,} \\
$R^2$ & {all_row["r_squared"]:.3f} & {violent_row["r_squared"]:.3f} & {property_row["r_squared"]:.3f} \\
Tract-by-ethnicity FE & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes \\
Clustered SEs & Tract & Tract & Tract \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}
\footnotesize
\item Notes: The dependent variable is $\log(1+\text{{Incidents}}_{{gct}})$, where $g$ indexes complainant ethnicity, $c$ indexes census tract, and $t$ indexes quarter. The coefficient is on an indicator for Hispanic complainants interacted with the Trump-era period beginning in 2017Q1. The sample period is 2015Q3 through 2019Q4. All models include tract-by-ethnicity fixed effects and quarter fixed effects. Standard errors are clustered by census tract. Approximate percent change is calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)

serious_row = get_result("Serious")
low_row = get_result("Low-level")
noncrim_row = get_result("Non-criminal")

print()
print("=" * 80)
print("LATEX TABLE CODE: ALL SIX OUTCOMES")
print("=" * 80)

latex_table_six = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Effect of Trump-Era Enforcement on Hispanic Police Reporting: Census Tract Panel}}
\label{{tab:did_results_tract_six}}
\begin{{threeparttable}}
\begin{{tabular}}{{lcccccc}}
\toprule
 & (1) & (2) & (3) & (4) & (5) & (6) \\
 & All & Serious & Violent & Property & Low-level & Non-criminal \\
\midrule
$Hispanic \times TrumpEra$
 & {all_row["coef_with_stars"]}
 & {serious_row["coef_with_stars"]}
 & {violent_row["coef_with_stars"]}
 & {property_row["coef_with_stars"]}
 & {low_row["coef_with_stars"]}
 & {noncrim_row["coef_with_stars"]} \\
 & {all_row["se_parentheses"]}
 & {serious_row["se_parentheses"]}
 & {violent_row["se_parentheses"]}
 & {property_row["se_parentheses"]}
 & {low_row["se_parentheses"]}
 & {noncrim_row["se_parentheses"]} \\
\addlinespace
Approx. pct. change
 & {all_row["approx_percent_change"]:.2f}
 & {serious_row["approx_percent_change"]:.2f}
 & {violent_row["approx_percent_change"]:.2f}
 & {property_row["approx_percent_change"]:.2f}
 & {low_row["approx_percent_change"]:.2f}
 & {noncrim_row["approx_percent_change"]:.2f} \\
\midrule
Observations
 & {all_row["n"]:,}
 & {serious_row["n"]:,}
 & {violent_row["n"]:,}
 & {property_row["n"]:,}
 & {low_row["n"]:,}
 & {noncrim_row["n"]:,} \\
$R^2$
 & {all_row["r_squared"]:.3f}
 & {serious_row["r_squared"]:.3f}
 & {violent_row["r_squared"]:.3f}
 & {property_row["r_squared"]:.3f}
 & {low_row["r_squared"]:.3f}
 & {noncrim_row["r_squared"]:.3f} \\
Tract-by-ethnicity FE & Yes & Yes & Yes & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes & Yes & Yes & Yes \\
Clustered SEs & Tract & Tract & Tract & Tract & Tract & Tract \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}
\footnotesize
\item Notes: The dependent variable is $\log(1+\text{{Incidents}}_{{gct}})$, where $g$ indexes complainant ethnicity, $c$ indexes census tract, and $t$ indexes quarter. The coefficient is on an indicator for Hispanic complainants interacted with the Trump-era period beginning in 2017Q1. The sample period is 2015Q4 through 2018Q4. All models include tract-by-ethnicity fixed effects and quarter fixed effects. Standard errors are clustered by census tract. Approximate percent change is calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table_six)

print()
print("Done")