# Divides serious incidents into murder, financial, and nonfinancial categories using offense-text rules.
# Builds a tract-quarter subgroup panel and estimates DiD effects for each category.
# Saves classification definitions, audit counts, and regression results.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import os
import runpy

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

incident_file = os.path.join(data_folder, "dallas_police_incidents_incident_level_tract.csv")
main_panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")
classification_file = os.path.join(data_folder, "offincident_classification.py")

subgroup_panel_output = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_serious_subgroups.csv")
results_output = os.path.join(output_folder, "did_serious_subgroups_results.csv")
definition_output = os.path.join(output_folder, "serious_subgroup_offense_definitions.csv")
audit_output = os.path.join(output_folder, "serious_subgroup_audit.csv")

os.makedirs(output_folder, exist_ok=True)

expected_start = "2015Q4"
expected_end = "2018Q4"
post_start = "2017Q1"


def clean_offincident(x):
    if pd.isna(x):
        return "[MISSING]"
    x = str(x).strip().upper()
    if x == "":
        return "[MISSING]"
    return x


def parse_offincident_values(x):
    if pd.isna(x):
        return []
    vals = [clean_offincident(v) for v in str(x).split(" | ")]
    return [v for v in vals if v != "[MISSING]"]


def is_financial_offense(x):
    x = clean_offincident(x)
    return "ROBBERY" in x or "BURGLARY" in x or "THEFT" in x or x == "BMV" or x.startswith("BMV ") or x.startswith("BMV (") or "UNAUTHORIZED USE OF MOTOR VEH" in x or "UUMV" in x


def is_murder_offense(x):
    x = clean_offincident(x)
    return "MURDER" in x


print("Reading classification file...")

classification = runpy.run_path(classification_file)

violent_set = set(clean_offincident(x) for x in classification["violent_crime_values"])
property_set = set(clean_offincident(x) for x in classification["property_crime_values"])
serious_set = violent_set | property_set

definition_rows = [
    {
        "offincident": offense,
        "main_serious_group": "Violent" if offense in violent_set else "Property",
        "financial": int(is_financial_offense(offense)),
        "murder_placebo": int(is_murder_offense(offense))
    }
    for offense in sorted(serious_set)
]

definitions = pd.DataFrame(definition_rows)
definitions.to_csv(definition_output, index=False)

print()
print("=" * 80)
print("MURDER PLACEBO OFFENSE VALUES")
print("=" * 80)
print(definitions.loc[definitions["murder_placebo"] == 1, "offincident"].to_string(index=False))

print()
print("Financial serious offense values:", int(definitions["financial"].sum()))
print("Non-financial serious offense values:", int((definitions["financial"] == 0).sum()))

print()
print("Reading incident-level tract file...")

inc = pd.read_csv(incident_file, low_memory=False)

required_incident_cols = ["incidentnum", "quarter", "tract_geoid", "eth_group", "serious_crime", "offincident_values"]
missing = [c for c in required_incident_cols if c not in inc.columns]

if missing:
    raise ValueError("Missing columns from incident-level file: " + str(missing))

inc["tract_geoid"] = inc["tract_geoid"].astype(str)
inc["quarter"] = inc["quarter"].astype(str)
inc["eth_group"] = inc["eth_group"].astype(str)

if inc["serious_crime"].dtype == bool:
    inc["serious_flag"] = inc["serious_crime"]
else:
    inc["serious_flag"] = inc["serious_crime"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

inc["offense_list"] = inc["offincident_values"].apply(parse_offincident_values)

inc["has_financial_serious_offense"] = inc["offense_list"].apply(lambda vals: any((v in serious_set) and is_financial_offense(v) for v in vals))
inc["has_nonfinancial_serious_offense"] = inc["offense_list"].apply(lambda vals: any((v in serious_set) and (not is_financial_offense(v)) for v in vals))
inc["has_murder_offense"] = inc["offense_list"].apply(lambda vals: any((v in serious_set) and is_murder_offense(v) for v in vals))

inc["financial_serious"] = inc["serious_flag"] & inc["has_financial_serious_offense"]
inc["nonfinancial_serious"] = inc["serious_flag"] & ~inc["financial_serious"]
inc["murder"] = inc["serious_flag"] & inc["has_murder_offense"]

partition_check = inc.loc[inc["serious_flag"], "financial_serious"].astype(int) + inc.loc[inc["serious_flag"], "nonfinancial_serious"].astype(int)

if not (partition_check == 1).all():
    raise ValueError("Financial and non-financial groups do not partition Serious.")

if (inc["murder"] & ~inc["serious_flag"]).any():
    raise ValueError("A murder-placebo incident was not classified as Serious.")

mixed_serious = inc["serious_flag"] & inc["has_financial_serious_offense"] & inc["has_nonfinancial_serious_offense"]

audit = pd.DataFrame([
    {"metric": "Unique incident numbers", "value": inc["incidentnum"].nunique()},
    {"metric": "Serious incidents", "value": int(inc["serious_flag"].sum())},
    {"metric": "Murder placebo incidents", "value": int(inc["murder"].sum())},
    {"metric": "Financial serious incidents", "value": int(inc["financial_serious"].sum())},
    {"metric": "Non-financial serious incidents", "value": int(inc["nonfinancial_serious"].sum())},
    {"metric": "Serious incidents containing both financial and non-financial serious offense values", "value": int(mixed_serious.sum())}
])

audit.to_csv(audit_output, index=False)

print()
print("=" * 80)
print("INCIDENT CLASSIFICATION AUDIT")
print("=" * 80)
print(audit.to_string(index=False))

if mixed_serious.sum() > 0:
    print()
    print("NOTE: Mixed serious incidents are assigned to Financial if they contain at least one financial serious offense value.")

print()
print("Reading existing main panel...")

main_panel = pd.read_csv(main_panel_file, low_memory=False)

main_panel["tract_geoid"] = main_panel["tract_geoid"].astype(str)
main_panel["quarter"] = main_panel["quarter"].astype(str)
main_panel["eth_group"] = main_panel["eth_group"].astype(str)

quarters = sorted(main_panel["quarter"].dropna().unique().tolist(), key=lambda x: pd.Period(x, freq="Q"))
expected_quarters = pd.period_range(expected_start, expected_end, freq="Q").astype(str).tolist()

if quarters != expected_quarters:
    raise ValueError("Main panel quarter range does not equal 2015Q4-2018Q4.\nFound: " + str(quarters))

tracts = sorted(main_panel["tract_geoid"].dropna().unique().tolist())
eth_groups = ["Hispanic", "Non-Hispanic"]
outcomes = ["Serious", "Murder", "Financial", "Non-financial"]

print()
print("Tracts:", len(tracts))
print("Quarters:", len(quarters))
print("Expected observations per regression:", len(tracts) * len(quarters) * len(eth_groups))

outcome_flags = {
    "Serious": "serious_flag",
    "Murder": "murder",
    "Financial": "financial_serious",
    "Non-financial": "nonfinancial_serious"
}

count_frames = []

for outcome, flag in outcome_flags.items():
    temp = inc[inc[flag]].groupby(["tract_geoid", "quarter", "eth_group"]).agg(incident_count=("incidentnum", "nunique")).reset_index()
    temp["outcome_group"] = outcome
    count_frames.append(temp)

counts = pd.concat(count_frames, ignore_index=True)

full_index = pd.MultiIndex.from_product(
    [tracts, quarters, eth_groups, outcomes],
    names=["tract_geoid", "quarter", "eth_group", "outcome_group"]
).to_frame(index=False)

panel = full_index.merge(counts, on=["tract_geoid", "quarter", "eth_group", "outcome_group"], how="left")

panel["incident_count"] = panel["incident_count"].fillna(0).astype(int)
panel["log_incident_count"] = np.log1p(panel["incident_count"])
panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["post"] = np.where(pd.PeriodIndex(panel["quarter"], freq="Q") >= pd.Period(post_start, freq="Q"), 1, 0)
panel["did"] = panel["hispanic"] * panel["post"]
panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

panel.to_csv(subgroup_panel_output, index=False)

new_serious = panel[panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "new_serious_count"})
old_serious = main_panel[main_panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "old_serious_count"})

check = new_serious.merge(old_serious, on=["tract_geoid", "quarter", "eth_group"], how="outer")
check["new_serious_count"] = check["new_serious_count"].fillna(0)
check["old_serious_count"] = check["old_serious_count"].fillna(0)

mismatches = check[check["new_serious_count"] != check["old_serious_count"]]

if len(mismatches) > 0:
    print()
    print("First serious-count mismatches:")
    print(mismatches.head(20).to_string(index=False))
    raise ValueError(f"Rebuilt Serious counts do not match the existing main panel in {len(mismatches)} cells.")

print()
print("CHECK PASSED: rebuilt Serious counts exactly match the existing main panel.")

results_rows = []

for outcome in outcomes:
    print()
    print("=" * 80)
    print("Running outcome:", outcome)
    print("=" * 80)

    df = panel[panel["outcome_group"] == outcome].copy()

    formula = "log_incident_count ~ did + C(tract_eth_fe) + C(quarter)"
    model = smf.ols(formula=formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["tract_geoid"]})

    coef = model.params["did"]
    se = model.bse["did"]
    pval = model.pvalues["did"]
    n = int(model.nobs)
    clusters = df["tract_geoid"].nunique()
    r2 = model.rsquared
    approx_pct = 100 * (np.exp(coef) - 1)
    mean_log = df["log_incident_count"].mean()
    mean_incidents = df["incident_count"].mean()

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
        "mean_log_outcome": mean_log,
        "average_incidents": mean_incidents,
        "n": n,
        "clusters": clusters,
        "r_squared": r2
    })

    print("coef:", f"{coef:.6f}")
    print("se:", f"{se:.6f}")
    print("p-value:", f"{pval:.6f}")
    print("approx percent change:", f"{approx_pct:.3f}")
    print("mean log outcome:", f"{mean_log:.3f}")
    print("average incidents:", f"{mean_incidents:.3f}")
    print("n:", n)
    print("clusters:", clusters)
    print("r-squared:", f"{r2:.6f}")

results = pd.DataFrame(results_rows)
results.to_csv(results_output, index=False)

print()
print("=" * 80)
print("SUMMARY RESULTS")
print("=" * 80)
print(results[["outcome", "coef_with_stars", "se_parentheses", "approx_percent_change", "mean_log_outcome", "average_incidents", "n", "clusters", "r_squared"]].to_string(index=False))


def get_result(outcome):
    return results[results["outcome"] == outcome].iloc[0]


serious = get_result("Serious")
murder = get_result("Murder")
financial = get_result("Financial")
nonfinancial = get_result("Non-financial")

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Difference-in-Differences Estimates: Serious Incident Subgroups}}
\label{{tab:serious_subgroups}}
\begin{{threeparttable}}
\begin{{tabular}}{{lcccc}}
\toprule
 & (1) & (2) & (3) & (4) \\
 & Serious & Murder & Financial & Non-financial \\
\midrule
$Hispanic \times TrumpEra$
 & {serious["coef_with_stars"]}
 & {murder["coef_with_stars"]}
 & {financial["coef_with_stars"]}
 & {nonfinancial["coef_with_stars"]} \\
 & {serious["se_parentheses"]}
 & {murder["se_parentheses"]}
 & {financial["se_parentheses"]}
 & {nonfinancial["se_parentheses"]} \\
\addlinespace
Approx. pct. change
 & {serious["approx_percent_change"]:.2f}
 & {murder["approx_percent_change"]:.2f}
 & {financial["approx_percent_change"]:.2f}
 & {nonfinancial["approx_percent_change"]:.2f} \\
Mean of outcome
 & {serious["mean_log_outcome"]:.2f}
 & {murder["mean_log_outcome"]:.2f}
 & {financial["mean_log_outcome"]:.2f}
 & {nonfinancial["mean_log_outcome"]:.2f} \\
Average incidents
 & {serious["average_incidents"]:.2f}
 & {murder["average_incidents"]:.2f}
 & {financial["average_incidents"]:.2f}
 & {nonfinancial["average_incidents"]:.2f} \\
\midrule
Observations
 & {serious["n"]:,}
 & {murder["n"]:,}
 & {financial["n"]:,}
 & {nonfinancial["n"]:,} \\
$R^2$
 & {serious["r_squared"]:.3f}
 & {murder["r_squared"]:.3f}
 & {financial["r_squared"]:.3f}
 & {nonfinancial["r_squared"]:.3f} \\
Tract-by-ethnicity FE & Yes & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes & Yes \\
Clustered SEs & Tract & Tract & Tract & Tract \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}
\footnotesize
\item Notes: The dependent variable is $\log(1+\text{{Incidents}}_{{gct}})$. Financial serious offenses follow the split used by J\'acome and include burglary, robbery, theft, and motor-vehicle theft. Non-financial serious offenses are all remaining serious offenses. Murder is used as a placebo outcome. The sample period is 2015Q4 through 2018Q4, and the Trump/Secure Communities period begins in 2017Q1. All models include tract-by-ethnicity fixed effects and quarter fixed effects. Standard errors are clustered by census tract. Approximate percent change is calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print()
print("=" * 80)
print("LATEX TABLE")
print("=" * 80)
print(latex_table)

print()
print("Saved:")
print(subgroup_panel_output)
print(results_output)
print(definition_output)
print(audit_output)

print()
print("Done")