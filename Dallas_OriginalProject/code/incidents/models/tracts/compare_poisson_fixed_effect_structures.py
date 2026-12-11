# Compares baseline log-count OLS with Poisson models using two different fixed-effect structures.
# Contrasts tract-by-ethnicity fixed effects with a tract-only specification for serious-crime subgroups.

import os
import runpy
import warnings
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

def fmt_irr(r):
    return f"{r['irr']:.3f}{r['stars']}"

def fmt_irr_se(r):
    return f"({r['irr_se']:.3f})"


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
    raise ValueError("Financial and non-financial lists overlap.")

if financial_set | nonfinancial_set != serious_set:
    missing = sorted(serious_set - (financial_set | nonfinancial_set))
    extra = sorted((financial_set | nonfinancial_set) - serious_set)
    raise ValueError("Financial and non-financial lists do not partition Serious.\nMissing: " + str(missing) + "\nExtra: " + str(extra))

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

if inc["incidentnum"].duplicated().any():
    raise ValueError("Incident-level file contains duplicate incidentnum values.")

inc["tract_geoid"] = inc["tract_geoid"].astype(str)
inc["quarter"] = inc["quarter"].astype(str)
inc["eth_group"] = inc["eth_group"].astype(str)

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
print("Mixed incidents assigned to Financial:", f"{mixed_serious.sum():,}")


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
    raise ValueError("Main panel does not cover exactly 2015Q4-2018Q4.")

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
print("Tract-ethnicity groups:", len(tracts) * len(eth_groups))
print("Observations per balanced outcome panel:", f"{expected_n:,}")


print()
print("STEP 4: Verify Serious counts")

new_serious = panel[panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "new_count"})
old_serious = main_panel[main_panel["outcome_group"] == "Serious"][["tract_geoid", "quarter", "eth_group", "incident_count"]].rename(columns={"incident_count": "old_count"})

check = new_serious.merge(old_serious, on=["tract_geoid", "quarter", "eth_group"], how="outer").fillna(0)
mismatches = check[check["new_count"] != check["old_count"]]

if len(mismatches) > 0:
    print(mismatches.head(20).to_string(index=False))
    raise ValueError(f"Rebuilt Serious counts differ from main panel in {len(mismatches)} cells.")

print("CHECK PASSED: Serious counts match main panel exactly.")


print()
print("STEP 5: Run three specifications")

results = {}

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    print()
    print("=" * 90)
    print(outcome)
    print("=" * 90)

    df = panel[panel["outcome_group"] == outcome].copy()

    print()
    print("A. BASELINE: tract x ethnicity FE")

    baseline = smf.ols("log_incident_count ~ did + C(tract_eth_fe) + C(quarter)", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["tract_geoid"]})

    baseline_beta = baseline.params["did"]
    baseline_se = baseline.bse["did"]
    baseline_p = baseline.pvalues["did"]

    print("Coefficient:", f"{baseline_beta:.6f}")
    print("SE:", f"{baseline_se:.6f}")
    print("p-value:", f"{baseline_p:.6f}")
    print("N:", f"{int(baseline.nobs):,}")


    print()
    print("B. POISSON: tract x ethnicity FE")

    current_df = df.copy()
    tract_eth_totals = current_df.groupby("tract_eth_fe")["incident_count"].transform("sum")
    zero_tract_eth_groups = current_df.loc[tract_eth_totals == 0, "tract_eth_fe"].nunique()
    current_df = current_df[tract_eth_totals > 0].copy()

    current = smf.glm("incident_count ~ did + C(tract_eth_fe) + C(quarter)", data=current_df, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": current_df["tract_geoid"]}, maxiter=200)

    current_beta = current.params["did"]
    current_beta_se = current.bse["did"]
    current_p = current.pvalues["did"]
    current_irr = np.exp(current_beta)
    current_irr_se = current_irr * current_beta_se

    print("All-zero tract x ethnicity groups omitted:", zero_tract_eth_groups)
    print("Poisson coefficient:", f"{current_beta:.6f}")
    print("Poisson coefficient SE:", f"{current_beta_se:.6f}")
    print("IRR:", f"{current_irr:.6f}")
    print("IRR SE:", f"{current_irr_se:.6f}")
    print("p-value:", f"{current_p:.6f}")
    print("N:", f"{int(current.nobs):,}")


    print()
    print("C. POISSON: Jacome-style tract FE")

    jacome_df = df.copy()
    tract_totals = jacome_df.groupby("tract_geoid")["incident_count"].transform("sum")
    zero_tracts = jacome_df.loc[tract_totals == 0, "tract_geoid"].nunique()

    print("Tracts with zero outcome across both ethnicities and all quarters:", zero_tracts)
    print("Attempting full balanced-sample Jacome-style Poisson...")

    jacome_full_success = True

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            jacome = smf.glm("incident_count ~ hispanic + did + C(tract_geoid) + C(quarter)", data=jacome_df, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": jacome_df["tract_geoid"]}, maxiter=300)

        if not jacome.converged:
            jacome_full_success = False

    except Exception as e:
        print("Full-sample Jacome-style Poisson failed:")
        print(str(e))
        jacome_full_success = False

    if jacome_full_success:
        jacome_used_df = jacome_df.copy()
        jacome_sample_label = "Full balanced sample"
    else:
        print()
        print("Full-sample model did not converge.")
        print("Retrying after removing tracts with zero outcome in every cell.")

        jacome_used_df = jacome_df[tract_totals > 0].copy()
        jacome = smf.glm("incident_count ~ hispanic + did + C(tract_geoid) + C(quarter)", data=jacome_used_df, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": jacome_used_df["tract_geoid"]}, maxiter=300)
        jacome_sample_label = "All-zero tracts omitted"

    jacome_beta = jacome.params["did"]
    jacome_beta_se = jacome.bse["did"]
    jacome_p = jacome.pvalues["did"]
    jacome_irr = np.exp(jacome_beta)
    jacome_irr_se = jacome_irr * jacome_beta_se

    print("Sample rule:", jacome_sample_label)
    print("Converged:", jacome.converged)
    print("Poisson coefficient:", f"{jacome_beta:.6f}")
    print("Poisson coefficient SE:", f"{jacome_beta_se:.6f}")
    print("IRR:", f"{jacome_irr:.6f}")
    print("IRR SE:", f"{jacome_irr_se:.6f}")
    print("p-value:", f"{jacome_p:.6f}")
    print("N:", f"{int(jacome.nobs):,}")


    results[outcome] = {
        "baseline": {
            "coef": baseline_beta,
            "se": baseline_se,
            "p": baseline_p,
            "stars": get_stars(baseline_p),
            "n": int(baseline.nobs)
        },
        "current": {
            "beta": current_beta,
            "beta_se": current_beta_se,
            "p": current_p,
            "stars": get_stars(current_p),
            "irr": current_irr,
            "irr_se": current_irr_se,
            "n": int(current.nobs),
            "zero_groups": zero_tract_eth_groups
        },
        "jacome": {
            "beta": jacome_beta,
            "beta_se": jacome_beta_se,
            "p": jacome_p,
            "stars": get_stars(jacome_p),
            "irr": jacome_irr,
            "irr_se": jacome_irr_se,
            "n": int(jacome.nobs),
            "zero_tracts": zero_tracts,
            "sample_label": jacome_sample_label
        }
    }


print()
print("STEP 6: Side-by-side comparison")

summary_rows = []

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    r = results[outcome]

    summary_rows.append({
        "Outcome": outcome,
        "Baseline": f"{r['baseline']['coef']:.3f}{r['baseline']['stars']}",
        "Baseline N": r["baseline"]["n"],
        "Current Poisson IRR": f"{r['current']['irr']:.3f}{r['current']['stars']}",
        "Current N": r["current"]["n"],
        "Jacome Poisson IRR": f"{r['jacome']['irr']:.3f}{r['jacome']['stars']}",
        "Jacome N": r["jacome"]["n"]
    })

summary = pd.DataFrame(summary_rows)

print()
print(summary.to_string(index=False))


print()
print("STEP 7: Difference between Poisson estimates")

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    current_irr = results[outcome]["current"]["irr"]
    jacome_irr = results[outcome]["jacome"]["irr"]

    print()
    print(outcome)
    print("Current tract x ethnicity FE IRR:", f"{current_irr:.4f}")
    print("Jacome-style tract FE IRR:", f"{jacome_irr:.4f}")
    print("Difference in IRR:", f"{jacome_irr - current_irr:+.4f}")


print()
print("STEP 8: LaTeX comparison table")

def bcoef(outcome):
    r = results[outcome]["baseline"]
    return f"{r['coef']:.3f}{r['stars']}"

def bse(outcome):
    return f"({results[outcome]['baseline']['se']:.3f})"

def cirr(outcome):
    return fmt_irr(results[outcome]["current"])

def cse(outcome):
    return fmt_irr_se(results[outcome]["current"])

def jirr(outcome):
    return fmt_irr(results[outcome]["jacome"])

def jse(outcome):
    return fmt_irr_se(results[outcome]["jacome"])

def bn(outcome):
    return f"{results[outcome]['baseline']['n']:,}"

def cn(outcome):
    return f"{results[outcome]['current']['n']:,}"

def jn(outcome):
    return f"{results[outcome]['jacome']['n']:,}"

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Poisson Estimates under Alternative Fixed-Effect Structures}}
\label{{tab:poisson_fe_comparison}}
\begin{{threeparttable}}
\begin{{tabular}}{{lccc}}
\toprule
& Baseline & Poisson: Tract $\times$ Ethnicity FE & Poisson: Tract FE \\
\midrule
\multicolumn{{4}}{{l}}{{\textit{{Panel A: Serious Crimes}}}} \\
Hispanic $\times$ Post & {bcoef("Serious")} & {cirr("Serious")} & {jirr("Serious")} \\
& {bse("Serious")} & {cse("Serious")} & {jse("Serious")} \\
Observations & {bn("Serious")} & {cn("Serious")} & {jn("Serious")} \\
\addlinespace

\multicolumn{{4}}{{l}}{{\textit{{Panel B: Murder}}}} \\
Hispanic $\times$ Post & {bcoef("Murder")} & {cirr("Murder")} & {jirr("Murder")} \\
& {bse("Murder")} & {cse("Murder")} & {jse("Murder")} \\
Observations & {bn("Murder")} & {cn("Murder")} & {jn("Murder")} \\
\addlinespace

\multicolumn{{4}}{{l}}{{\textit{{Panel C: Financial Serious Crimes}}}} \\
Hispanic $\times$ Post & {bcoef("Financial")} & {cirr("Financial")} & {jirr("Financial")} \\
& {bse("Financial")} & {cse("Financial")} & {jse("Financial")} \\
Observations & {bn("Financial")} & {cn("Financial")} & {jn("Financial")} \\
\addlinespace

\multicolumn{{4}}{{l}}{{\textit{{Panel D: Non-Financial Serious Crimes}}}} \\
Hispanic $\times$ Post & {bcoef("Non-Financial")} & {cirr("Non-Financial")} & {jirr("Non-Financial")} \\
& {bse("Non-Financial")} & {cse("Non-Financial")} & {jse("Non-Financial")} \\
Observations & {bn("Non-Financial")} & {cn("Non-Financial")} & {jn("Non-Financial")} \\
\midrule
Quarter FE & Yes & Yes & Yes \\
Tract $\times$ ethnicity FE & Yes & Yes & No \\
Tract FE & -- & -- & Yes \\
Hispanic main effect & Absorbed & Absorbed & Yes \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The baseline column estimates the main linear fixed-effects specification using $\ln(1+\text{{incidents}})$ as the dependent variable. The second column estimates Poisson models using tract-by-ethnicity and quarter fixed effects and reports incidence-rate ratios. Tract-by-ethnicity groups with zero incidents in every sample quarter are omitted from these Poisson specifications. The third column follows the fixed-effect structure in J\'acome's Eq.\ (2), using tract fixed effects, a Hispanic indicator, and quarter fixed effects. The script first attempts to estimate this specification using the complete balanced panel; if numerical convergence fails because of all-zero tract groups, those tracts are omitted and the model is re-estimated. Standard errors are clustered by census tract. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)


print()
print("STEP 9: Sample diagnostics")

for outcome in ["Serious", "Murder", "Financial", "Non-Financial"]:
    r = results[outcome]

    print()
    print(outcome)
    print("Balanced-panel N:", f"{r['baseline']['n']:,}")
    print("All-zero tract x ethnicity groups:", r["current"]["zero_groups"])
    print("Current Poisson N:", f"{r['current']['n']:,}")
    print("All-zero tracts:", r["jacome"]["zero_tracts"])
    print("Jacome-style Poisson N:", f"{r['jacome']['n']:,}")
    print("Jacome-style sample rule:", r["jacome"]["sample_label"])

print()
print("Done.")