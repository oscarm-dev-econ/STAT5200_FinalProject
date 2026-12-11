# Tests alternative DiD specifications using the beat-quarter panel.
# Compares richer fixed effects, beat-specific trends, and alternative count transformations.
# Saves regression summaries and a side-by-side LaTeX table.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

panel_file = os.path.join(data_folder, "dallas_police_incidents_beat_quarter_panel.csv")
results_file = os.path.join(output_folder, "did_alternative_specs_results.csv")
wide_file = os.path.join(output_folder, "did_alternative_specs_wide.csv")
latex_file = os.path.join(output_folder, "did_alternative_specs_latex.txt")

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
panel["beat_quarter_fe"] = panel["beat"] + "_" + panel["quarter"]
panel["quarter_period"] = panel["quarter_date"].dt.to_period("Q")
panel["quarter_num"] = panel["quarter_period"].apply(lambda x: x.ordinal)
panel["quarter_num"] = panel["quarter_num"] - panel["quarter_num"].min()
panel["asinh_incident_count"] = np.arcsinh(panel["incident_count"])

specs = [
    {
        "spec": "1_baseline",
        "description": "Beat-by-ethnicity FE + quarter FE",
        "outcome_var": "log_incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(quarter)",
        "effect_type": "approx_percent"
    },
    {
        "spec": "2_beat_quarter_fe",
        "description": "Beat-by-ethnicity FE + beat-by-quarter FE",
        "outcome_var": "log_incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(beat_quarter_fe)",
        "effect_type": "approx_percent"
    },
    {
        "spec": "3_beat_linear_trends",
        "description": "Beat-by-ethnicity FE + quarter FE + beat linear trends",
        "outcome_var": "log_incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(quarter) + C(beat):quarter_num",
        "effect_type": "approx_percent"
    },
    {
        "spec": "4_beat_eth_linear_trends",
        "description": "Beat-by-ethnicity FE + quarter FE + beat-by-ethnicity linear trends",
        "outcome_var": "log_incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(quarter) + C(beat_eth_fe):quarter_num",
        "effect_type": "approx_percent"
    },
    {
        "spec": "5_asinh",
        "description": "Asinh reports, beat-by-ethnicity FE + quarter FE",
        "outcome_var": "asinh_incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(quarter)",
        "effect_type": "asinh"
    },
    {
        "spec": "6_level_count",
        "description": "Level reports, beat-by-ethnicity FE + quarter FE",
        "outcome_var": "incident_count",
        "formula_rhs": "did + C(beat_eth_fe) + C(quarter)",
        "effect_type": "level"
    }
]

def get_stars(p_value):
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""

def get_effect_value(coef, effect_type):
    if effect_type == "approx_percent":
        return 100 * (np.exp(coef) - 1)

    if effect_type == "asinh":
        return 100 * (np.exp(coef) - 1)

    return coef

def get_effect_label(effect_type):
    if effect_type == "level":
        return "level_change"

    if effect_type == "asinh":
        return "approx_percent_change_asinh"

    return "approx_percent_change"

results = []

for outcome in outcomes:
    df = panel[panel["outcome_group"] == outcome].copy()

    print()
    print("Outcome:", outcome)

    for spec in specs:
        print("  Running:", spec["spec"])

        formula = spec["outcome_var"] + " ~ " + spec["formula_rhs"]

        try:
            model = smf.ols(formula=formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["beat"]})

            coef = model.params["did"]
            se = model.bse["did"]
            t_stat = model.tvalues["did"]
            p_value = model.pvalues["did"]
            ci_low = coef - 1.96 * se
            ci_high = coef + 1.96 * se
            stars = get_stars(p_value)
            effect_value = get_effect_value(coef, spec["effect_type"])
            effect_label = get_effect_label(spec["effect_type"])

            results.append({
                "outcome": outcome,
                "spec": spec["spec"],
                "description": spec["description"],
                "dependent_variable": spec["outcome_var"],
                "coef": coef,
                "se": se,
                "stars": stars,
                "coef_with_stars": f"{coef:.3f}{stars}",
                "se_parentheses": f"({se:.3f})",
                "t_stat": t_stat,
                "p_value": p_value,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "effect_label": effect_label,
                "effect_value": effect_value,
                "n": int(model.nobs),
                "clusters": df["beat"].nunique(),
                "r_squared": model.rsquared,
                "formula": formula
            })

        except Exception as e:
            print("    FAILED:", e)

            results.append({
                "outcome": outcome,
                "spec": spec["spec"],
                "description": spec["description"],
                "dependent_variable": spec["outcome_var"],
                "coef": np.nan,
                "se": np.nan,
                "stars": "",
                "coef_with_stars": "",
                "se_parentheses": "",
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "effect_label": get_effect_label(spec["effect_type"]),
                "effect_value": np.nan,
                "n": np.nan,
                "clusters": df["beat"].nunique(),
                "r_squared": np.nan,
                "formula": formula
            })

results_df = pd.DataFrame(results)
results_df.to_csv(results_file, index=False)

print()
print("Saved full results:")
print(results_file)

print()
print("Alternative DiD results:")
print(results_df[["outcome", "spec", "coef_with_stars", "se_parentheses", "effect_value", "n", "clusters", "r_squared"]])

wide_rows = []

for spec in specs:
    row = {"spec": spec["spec"], "description": spec["description"]}

    for outcome in outcomes:
        temp = results_df[(results_df["spec"] == spec["spec"]) & (results_df["outcome"] == outcome)]

        if len(temp) == 0:
            row[outcome] = ""
        else:
            coef_text = temp["coef_with_stars"].iloc[0]
            se_text = temp["se_parentheses"].iloc[0]
            row[outcome] = coef_text + " " + se_text

    wide_rows.append(row)

wide_df = pd.DataFrame(wide_rows)
wide_df.to_csv(wide_file, index=False)

print()
print("Saved wide table:")
print(wide_file)

latex_lines = []
latex_lines.append("\\begin{table}[!htbp]\\centering")
latex_lines.append("\\caption{Alternative Difference-in-Differences Specifications}")
latex_lines.append("\\label{tab:did_alternative_specs}")
latex_lines.append("\\begin{tabular}{lrrrrrr}")
latex_lines.append("\\toprule")
latex_lines.append("Specification & Serious & Violent & Property & Low-level & Non-criminal & All \\\\")
latex_lines.append("\\midrule")

for _, row in wide_df.iterrows():
    latex_lines.append(
        f"{row['spec'].replace('_', ' ')} & {row['Serious']} & {row['Violent']} & {row['Property']} & {row['Low-level']} & {row['Non-criminal']} & {row['All']} \\\\"
    )

latex_lines.append("\\bottomrule")
latex_lines.append("\\end{tabular}")
latex_lines.append("\\begin{minipage}{0.98\\textwidth}")
latex_lines.append("\\vspace{0.1cm}")
latex_lines.append("\\footnotesize Notes: Each cell reports the coefficient on $\\text{Hispanic} \\times \\text{Post}$, with clustered standard errors in parentheses. Post equals one beginning in 2017Q1. The baseline specification includes beat-by-ethnicity fixed effects and quarter fixed effects. The beat-quarter specification includes beat-by-ethnicity fixed effects and beat-by-quarter fixed effects. Trend specifications add linear time trends. Standard errors are clustered by beat. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
latex_lines.append("\\end{minipage}")
latex_lines.append("\\end{table}")

with open(latex_file, "w", encoding="utf-8") as f:
    f.write("\n".join(latex_lines))

print()
print("Saved LaTeX table:")
print(latex_file)

print()
print("Specification guide:")
print("1_baseline: your current main specification.")
print("2_beat_quarter_fe: stronger local-shock control; compare Hispanic vs. non-Hispanic within the same beat-quarter.")
print("3_beat_linear_trends: controls for beat-specific gradual trends.")
print("4_beat_eth_linear_trends: controls for ethnicity-specific trends within beats; useful but demanding.")
print("5_asinh: alternative transformation to log(1 + count).")
print("6_level_count: raw count outcome; useful for scale, not usually the preferred main model.")

print()
print("Done.")