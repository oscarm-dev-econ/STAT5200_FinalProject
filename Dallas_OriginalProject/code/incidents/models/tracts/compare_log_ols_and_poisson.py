# Reconstructs serious-crime subgroups and compares log(1 + reports) OLS with Poisson count regressions.
# Uses tract-level clustering to check whether results depend on the regression model for incident counts.

import os
import runpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"
data_folder = os.path.join(root, "data")

incident_file = os.path.join(data_folder, "dallas_police_incidents_incident_level_tract.csv")
main_panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")
classification_file = os.path.join(data_folder, "offincident_classification.py")
subgroup_classification_file = os.path.join(data_folder, "serious_subgroup_classification.py")

start_q = "2015Q4"
end_q = "2018Q4"
post_q = "2017Q1"

def clean_offincident(x):
    if pd.isna(x):
        return "[MISSING]"
    x = str(x).strip().upper()
    return x if x != "" else "[MISSING]"

def parse_offincident_values(x):
    if pd.isna(x):
        return []
    vals = [clean_offincident(v) for v in str(x).split(" | ")]
    return [v for v in vals if v != "[MISSING]"]

def get_stars(p):
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""

print("STEP 1: Read classification files")

classification = runpy.run_path(classification_file)
subgroups = runpy.run_path(subgroup_classification_file)

violent_set = set(clean_offincident(x) for x in classification["violent_crime_values"])
property_set = set(clean_offincident(x) for x in classification["property_crime_values"])
serious_set = violent_set | property_set

murder_set = set(clean_offincident(x) for x in subgroups["murder_crime_values"])
financial_set = set(clean_offincident(x) for x in subgroups["financial_serious_crime_values"])
nonfinancial_set = set(clean_offincident(x) for x in subgroups["nonfinancial_serious_crime_values"])

if financial_set & nonfinancial_set:
    raise ValueError("Financial and non-financial offense lists overlap.")

if financial_set | nonfinancial_set != serious_set:
    missing = sorted(serious_set - (financial_set | nonfinancial_set))
    extra = sorted((financial_set | nonfinancial_set) - serious_set)
    raise ValueError("Financial and non-financial lists do not exactly partition Serious.\nMissing: " + str(missing) + "\nExtra: " + str(extra))

if not murder_set <= serious_set:
    raise ValueError("Murder list contains offenses outside Serious.")

print("Serious offense values:", len(serious_set))
print("Murder offense values:", len(murder_set))
print("Financial offense values:", len(financial_set))
print("Non-financial offense values:", len(nonfinancial_set))
print("CHECK PASSED: Financial and Non-Financial exactly partition Serious.")


print()
print("STEP 2: Read incident-level file")

inc = pd.read_csv(incident_file, low_memory=False)

required_cols = ["incidentnum", "quarter", "tract_geoid", "eth_group", "serious_crime", "offincident_values"]
missing_cols = [c for c in required_cols if c not in inc.columns]

if missing_cols:
    raise ValueError("Missing columns: " + str(missing_cols))

inc["tract_geoid"] = inc["tract_geoid"].astype(str)
inc["quarter"] = inc["quarter"].astype(str)
inc["eth_group"] = inc["eth_group"].astype(str)

if inc["incidentnum"].duplicated().any():
    raise ValueError("Incident-level file contains duplicate incidentnum values.")

inc["serious_flag"] = inc["serious_crime"] if inc["serious_crime"].dtype == bool else inc["serious_crime"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

inc["offense_list"] = inc["offincident_values"].apply(parse_offincident_values)
inc["has_financial_serious"] = inc["offense_list"].apply(lambda vals: any(v in financial_set for v in vals))
inc["has_nonfinancial_serious"] = inc["offense_list"].apply(lambda vals: any(v in nonfinancial_set for v in vals))
inc["has_murder"] = inc["offense_list"].apply(lambda vals: any(v in murder_set for v in vals))

inc["financial_serious"] = inc["serious_flag"] & inc["has_financial_serious"]
inc["nonfinancial_serious"] = inc["serious_flag"] & ~inc["has_financial_serious"]
inc["murder"] = inc["serious_flag"] & inc["has_murder"]

mixed_serious = inc["serious_flag"] & inc["has_financial_serious"] & inc["has_nonfinancial_serious"]
no_subgroup = inc["serious_flag"] & ~inc["has_financial_serious"] & ~inc["has_nonfinancial_serious"]

if no_subgroup.any():
    raise ValueError(f"{int(no_subgroup.sum())} serious incidents could not be assigned to Financial or Non-Financial.")

print("Incident rows:", f"{len(inc):,}")
print("Unique incidentnums:", f"{inc['incidentnum'].nunique():,}")
print("Serious incidents:", f"{inc['serious_flag'].sum():,}")
print("Murder incidents:", f"{inc['murder'].sum():,}")
print("Financial incidents:", f"{inc['financial_serious'].sum():,}")
print("Non-financial incidents:", f"{inc['nonfinancial_serious'].sum():,}")
print("Mixed financial/non-financial incidents assigned to Financial:", f"{mixed_serious.sum():,}")


print()
print("STEP 3: Construct balanced panel")

main_panel = pd.read_csv(main_panel_file, low_memory=False)

main_panel["tract_geoid"] = main_panel["tract_geoid"].astype(str)
main_panel["quarter"] = main_panel["quarter"].astype(str)
main_panel["eth_group"] = main_panel["eth_group"].astype(str)

quarters = pd.period_range(start_q, end_q, freq="Q").astype(str).tolist()
tracts = sorted(main_panel["tract_geoid"].dropna().unique().tolist())
eth_groups = ["Hispanic", "Non-Hispanic"]

main_quarters = sorted(main_panel["quarter"].dropna().unique().tolist(), key=lambda x: pd.Period(x, freq="Q"))

if main_quarters != quarters:
    raise ValueError("Main panel quarter range is not exactly 2015Q4-2018Q4.")

outcome_flags = {
    "Serious": "serious_flag",
    "Murder": "murder",
    "Financial": "financial_serious",
    "Non-Financial": "nonfinancial_serious"
}

count_frames = []

for outcome, flag in outcome_flags.items():
    temp = inc[inc[flag]].groupby(["tract_geoid", "quarter", "eth_group"]).agg(incident_count=("incidentnum", "nunique")).reset_index()
    temp["outcome_group"] = outcome
    count_frames.append(temp)

counts = pd.concat(count_frames, ignore_index=True)

full_index = pd.MultiIndex.from_product([tracts, quarters, eth_groups, list(outcome_flags.keys())], names=["tract_geoid", "quarter", "eth_group", "outcome_group"]).to_frame(index=False)

panel = full_index.merge(counts, on=["tract_geoid", "quarter", "eth_group", "outcome_group"], how="left")

panel["incident_count"] = panel["incident_count"].fillna(0).astype(int)
panel["log_incident_count"] = np.log1p(panel["incident_count"])
panel["hispanic"] = (panel["eth_group"] == "Hispanic").astype(int)
panel["post"] = (pd.PeriodIndex(panel["quarter"], freq="Q") >= pd.Period(post_q, freq="Q")).astype(int)
panel["did"] = panel["hispanic"] * panel["post"]
panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

expected_n = len(tracts) * len(quarters) * len(eth_groups)

print("Tracts:", len(tracts))
print("Quarters:", len(quarters))
print("Ethnicity groups:", len(eth_groups))
print("Observations per baseline regression:", f"{expected_n:,}")


print()
print("STEP 4: Verify Serious counts against main panel")

new_serious = panel[panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "new_count"})

old_serious = main_panel[main_panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "old_count"})

check = new_serious.merge(old_serious, on=["tract_geoid", "quarter", "eth_group"], how="outer").fillna(0)
mismatches = check[check["new_count"] != check["old_count"]]

if len(mismatches) > 0:
    print(mismatches.head(20).to_string(index=False))
    raise ValueError(f"Rebuilt Serious counts differ from main panel in {len(mismatches)} cells.")

print("CHECK PASSED: rebuilt Serious counts exactly match main panel.")


print()
print("STEP 5: Run baseline and Poisson specifications")

results = {}

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    print()
    print("=" * 80)
    print(outcome)
    print("=" * 80)

    df = panel[panel["outcome_group"] == outcome].copy()

    baseline = smf.ols("log_incident_count ~ did + C(tract_eth_fe) + C(quarter)", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["tract_geoid"]})

    baseline_beta = baseline.params["did"]
    baseline_se = baseline.bse["did"]
    baseline_p = baseline.pvalues["did"]
    baseline_stars = get_stars(baseline_p)

    poisson_df = df.copy()
    fe_totals = poisson_df.groupby("tract_eth_fe")["incident_count"].transform("sum")
    zero_fe = poisson_df.loc[fe_totals == 0, "tract_eth_fe"].nunique()

    print("Tract-ethnicity FE groups with zero outcome in every quarter:", zero_fe)

    poisson_df = poisson_df[fe_totals > 0].copy()

    poisson = smf.glm("incident_count ~ did + C(tract_eth_fe) + C(quarter)", data=poisson_df, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": poisson_df["tract_geoid"]})

    poisson_beta = poisson.params["did"]
    poisson_se = poisson.bse["did"]
    poisson_p = poisson.pvalues["did"]
    poisson_stars = get_stars(poisson_p)

    irr = np.exp(poisson_beta)
    irr_se = irr * poisson_se

    results[outcome] = {
        "baseline_coef": baseline_beta,
        "baseline_se": baseline_se,
        "baseline_p": baseline_p,
        "baseline_stars": baseline_stars,
        "baseline_mean": df["log_incident_count"].mean(),
        "baseline_n": int(baseline.nobs),
        "poisson_beta": poisson_beta,
        "poisson_beta_se": poisson_se,
        "poisson_p": poisson_p,
        "poisson_stars": poisson_stars,
        "irr": irr,
        "irr_se": irr_se,
        "poisson_mean": poisson_df["incident_count"].mean(),
        "poisson_n": int(poisson.nobs),
        "poisson_clusters": poisson_df["tract_geoid"].nunique(),
        "dropped_zero_fe": zero_fe
    }

    print("Baseline coefficient:", f"{baseline_beta:.6f}")
    print("Baseline SE:", f"{baseline_se:.6f}")
    print("Baseline p-value:", f"{baseline_p:.6f}")
    print("Poisson coefficient:", f"{poisson_beta:.6f}")
    print("Poisson coefficient SE:", f"{poisson_se:.6f}")
    print("Poisson IRR:", f"{irr:.6f}")
    print("Poisson IRR SE:", f"{irr_se:.6f}")
    print("Poisson p-value:", f"{poisson_p:.6f}")
    print("Baseline N:", f"{int(baseline.nobs):,}")
    print("Poisson N:", f"{int(poisson.nobs):,}")


print()
print("STEP 6: Summary")

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    r = results[outcome]
    print()
    print(outcome)
    print("Baseline:", f"{r['baseline_coef']:.3f}{r['baseline_stars']}", f"({r['baseline_se']:.3f})")
    print("Poisson IRR:", f"{r['irr']:.3f}{r['poisson_stars']}", f"({r['irr_se']:.3f})")


print()
print("STEP 7: LaTeX table")

def baseline_cell(outcome):
    r = results[outcome]
    return f"{r['baseline_coef']:.3f}{r['baseline_stars']}"

def baseline_se_cell(outcome):
    return f"({results[outcome]['baseline_se']:.3f})"

def poisson_cell(outcome):
    r = results[outcome]
    return f"{r['irr']:.3f}{r['poisson_stars']}"

def poisson_se_cell(outcome):
    return f"({results[outcome]['irr_se']:.3f})"

def baseline_mean(outcome):
    return f"{results[outcome]['baseline_mean']:.2f}"

def poisson_mean(outcome):
    return f"{results[outcome]['poisson_mean']:.2f}"

def baseline_n(outcome):
    return f"{results[outcome]['baseline_n']:,}"

def poisson_n(outcome):
    return f"{results[outcome]['poisson_n']:,}"

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Effect of Secure Communities on Reporting of Serious Crimes Using Alternative Regression Specifications}}
\label{{tab:alternative_poisson_serious}}
\begin{{threeparttable}}
\begin{{tabular}}{{lcccc}}
\toprule
& \multicolumn{{2}}{{c}}{{Serious Crimes}} & \multicolumn{{2}}{{c}}{{Murder}} \\
\cmidrule(lr){{2-3}} \cmidrule(lr){{4-5}}
& (1) & (2) & (3) & (4) \\
& Baseline & Poisson & Baseline & Poisson \\
\midrule
Hispanic $\times$ Post
& {baseline_cell("Serious")} & {poisson_cell("Serious")}
& {baseline_cell("Murder")} & {poisson_cell("Murder")} \\
& {baseline_se_cell("Serious")} & {poisson_se_cell("Serious")}
& {baseline_se_cell("Murder")} & {poisson_se_cell("Murder")} \\
\midrule
Mean of Outcome
& {baseline_mean("Serious")} & {poisson_mean("Serious")}
& {baseline_mean("Murder")} & {poisson_mean("Murder")} \\
Observations
& {baseline_n("Serious")} & {poisson_n("Serious")}
& {baseline_n("Murder")} & {poisson_n("Murder")} \\
Tract $\times$ ethnicity FE & Yes & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes & Yes \\
\midrule
\multicolumn{{5}}{{l}}{{\textit{{Panel B: Financial and Non-Financial Serious Crimes}}}} \\
\addlinespace
& \multicolumn{{2}}{{c}}{{Financial}} & \multicolumn{{2}}{{c}}{{Non-Financial}} \\
\cmidrule(lr){{2-3}} \cmidrule(lr){{4-5}}
& (5) & (6) & (7) & (8) \\
& Baseline & Poisson & Baseline & Poisson \\
\midrule
Hispanic $\times$ Post
& {baseline_cell("Financial")} & {poisson_cell("Financial")}
& {baseline_cell("Non-Financial")} & {poisson_cell("Non-Financial")} \\
& {baseline_se_cell("Financial")} & {poisson_se_cell("Financial")}
& {baseline_se_cell("Non-Financial")} & {poisson_se_cell("Non-Financial")} \\
\midrule
Mean of Outcome
& {baseline_mean("Financial")} & {poisson_mean("Financial")}
& {baseline_mean("Non-Financial")} & {poisson_mean("Non-Financial")} \\
Observations
& {baseline_n("Financial")} & {poisson_n("Financial")}
& {baseline_n("Non-Financial")} & {poisson_n("Non-Financial")} \\
Tract $\times$ ethnicity FE & Yes & Yes & Yes & Yes \\
Quarter FE & Yes & Yes & Yes & Yes \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} Baseline columns reproduce the linear fixed-effects specification using $\ln(1+\text{{incidents}})$ as the dependent variable. Poisson columns instead use the count of incidents as the dependent variable and report incidence-rate ratios, $\exp(\hat{{\beta}})$, for the Hispanic $\times$ Post interaction. Standard errors for the incidence-rate ratios are calculated using the delta method. All specifications include tract-by-ethnicity and quarter fixed effects, with standard errors clustered by census tract. The sample covers 2015Q4 through 2018Q4, and Post equals one beginning in 2017Q1. Financial serious offenses follow the explicit classification of burglary, robbery, theft, and motor-vehicle-theft-related offenses; Non-Financial offenses consist of the remaining serious offenses. Serious incidents containing both Financial and Non-Financial offense values are assigned to Financial. Tract-by-ethnicity groups with no incidents of a given outcome in any sample quarter do not contribute to the fixed-effects Poisson likelihood and are omitted from that Poisson regression. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)

print()
print("Done.")