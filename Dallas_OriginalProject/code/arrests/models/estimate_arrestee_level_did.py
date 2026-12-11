# Estimates an arrestee-level DiD for whether an arrestee is Hispanic, by complainant ethnicity and period.
# Matches arrests to reported incidents, includes quarter fixed effects, and clusters by incident number.

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"

incident_file = os.path.join(root, "data", "dallas_police_incidents_incident_level_tract.csv")
arrest_file = os.path.join(root, "data", "dallas_police_arrests_raw.csv")

start_q = pd.Period("2015Q4", freq="Q")
end_q = pd.Period("2018Q4", freq="Q")
treat_q = pd.Period("2017Q1", freq="Q")

def clean_text(x):
    if pd.isna(x):
        return "[MISSING]"
    x = str(x).strip()
    return x if x != "" else "[MISSING]"

def clean_incidentnum(x):
    return clean_text(x).upper()

def classify_arrestee(race, ethnic):
    race = clean_text(race)
    ethnic = clean_text(ethnic)

    if ethnic == "Hispanic or Latino":
        return "Hispanic"

    if race in ["Hispanic or Latino", "H"]:
        return "Hispanic"

    if race in ["Black", "White", "Asian", "Middle Eastern", "American Indian or Alaska Native", "Native Hawaiian/Pacific Islander", "NH", "Non-Hispanic or Latino"]:
        return "Non-Hispanic"

    return "Unknown"


print("STEP 1: Read incident-level file")

inc = pd.read_csv(incident_file, dtype={"incidentnum": str}, low_memory=False)

required_incident_cols = ["incidentnum", "quarter", "eth_group"]
missing_incident_cols = [c for c in required_incident_cols if c not in inc.columns]

if missing_incident_cols:
    raise ValueError("Missing incident-level columns: " + str(missing_incident_cols))

inc["incidentnum"] = inc["incidentnum"].apply(clean_incidentnum)
inc["quarter_period"] = pd.PeriodIndex(inc["quarter"].astype(str), freq="Q")

print("Incident rows:", f"{len(inc):,}")
print("Unique incidentnums:", f"{inc['incidentnum'].nunique():,}")
print("Quarter range:", inc["quarter_period"].min(), "to", inc["quarter_period"].max())

if inc["incidentnum"].duplicated().any():
    raise ValueError("Incident-level file contains duplicate incidentnum values.")

if inc["quarter_period"].min() > start_q or inc["quarter_period"].max() < end_q:
    raise ValueError("Incident-level file does not cover the full requested period.")

inc = inc[(inc["quarter_period"] >= start_q) & (inc["quarter_period"] <= end_q)].copy()
inc = inc[inc["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()

reporter_lookup = inc[["incidentnum", "eth_group"]].rename(columns={"eth_group": "reporter_eth_group"})

print("Hispanic-reported incidentnums:", f"{(reporter_lookup['reporter_eth_group'] == 'Hispanic').sum():,}")
print("Non-Hispanic-reported incidentnums:", f"{(reporter_lookup['reporter_eth_group'] == 'Non-Hispanic').sum():,}")


print()
print("STEP 2: Read arrests file")

arrests = pd.read_csv(arrest_file, usecols=["arrestnumber", "incidentnum", "ararrestdate", "race", "ethnic"], dtype=str, low_memory=False)

for c in ["arrestnumber", "incidentnum", "race", "ethnic"]:
    arrests[c] = arrests[c].apply(clean_text)

arrests["incidentnum"] = arrests["incidentnum"].apply(clean_incidentnum)
arrests["ararrestdate"] = pd.to_datetime(arrests["ararrestdate"], errors="coerce")

print("Raw arrest rows:", f"{len(arrests):,}")
print("Unique arrestnumbers:", f"{arrests.loc[arrests['arrestnumber'] != '[MISSING]', 'arrestnumber'].nunique():,}")
print("Unique incidentnums:", f"{arrests['incidentnum'].nunique():,}")
print("Missing arrest dates:", f"{arrests['ararrestdate'].isna().sum():,}")
print("Missing arrestnumbers:", f"{(arrests['arrestnumber'] == '[MISSING]').sum():,}")


print()
print("STEP 3: Check duplicate arrestnumbers")

has_number = arrests["arrestnumber"] != "[MISSING]"
duplicate_rows = arrests[has_number & arrests["arrestnumber"].duplicated(keep=False)].copy()

print("Rows belonging to duplicated arrestnumbers:", f"{len(duplicate_rows):,}")
print("Unique duplicated arrestnumbers:", f"{duplicate_rows['arrestnumber'].nunique():,}")

if len(duplicate_rows) > 0:
    duplicate_check = duplicate_rows.groupby("arrestnumber").agg(incidentnums=("incidentnum", "nunique"), arrest_dates=("ararrestdate", "nunique"), races=("race", "nunique"), ethnics=("ethnic", "nunique"))
    conflicts = duplicate_check[(duplicate_check["incidentnums"] > 1) | (duplicate_check["arrest_dates"] > 1) | (duplicate_check["races"] > 1) | (duplicate_check["ethnics"] > 1)]

    print("Duplicated arrestnumbers with conflicting information:", f"{len(conflicts):,}")

    if len(conflicts) > 0:
        print()
        print(conflicts.head(30).to_string())
        raise ValueError("Duplicate arrestnumbers contain conflicting information.")

arrests_with_number = arrests[has_number].drop_duplicates(subset=["arrestnumber"]).copy()
arrests_without_number = arrests[~has_number].drop_duplicates().copy()
arrests = pd.concat([arrests_with_number, arrests_without_number], ignore_index=True)

print("Arrest records after duplicate handling:", f"{len(arrests):,}")


print()
print("STEP 4: Restrict to 2015Q4-2018Q4")

arrests = arrests[arrests["ararrestdate"].notna()].copy()
arrests["quarter"] = arrests["ararrestdate"].dt.to_period("Q")
arrests = arrests[(arrests["quarter"] >= start_q) & (arrests["quarter"] <= end_q)].copy()

print("Arrest records in analysis window:", f"{len(arrests):,}")
print("Unique incidentnums in analysis window:", f"{arrests['incidentnum'].nunique():,}")


print()
print("STEP 5: Classify arrestee ethnicity")

arrests["arrestee_eth_group"] = arrests.apply(lambda r: classify_arrestee(r["race"], r["ethnic"]), axis=1)

print(arrests["arrestee_eth_group"].value_counts(dropna=False).to_string())

unknown_n = (arrests["arrestee_eth_group"] == "Unknown").sum()

print("Unknown arrestees excluded from regression:", f"{unknown_n:,}")

arrests = arrests[arrests["arrestee_eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()


print()
print("STEP 6: Match arrests to reporter ethnicity")

df = arrests.merge(reporter_lookup, on="incidentnum", how="inner", validate="many_to_one")

print("Matched classified arrestees:", f"{len(df):,}")
print("Unique matched incidentnums:", f"{df['incidentnum'].nunique():,}")

arrests_per_incident = df.groupby("incidentnum").size()

print("Matched incidents with multiple arrestees:", f"{(arrests_per_incident > 1).sum():,}")
print("Maximum arrestees for one incident:", f"{arrests_per_incident.max():,}")


print()
print("STEP 7: Construct regression variables")

df["arrestee_hispanic"] = (df["arrestee_eth_group"] == "Hispanic").astype(int)
df["reporter_hispanic"] = (df["reporter_eth_group"] == "Hispanic").astype(int)
df["post"] = (df["quarter"] >= treat_q).astype(int)
df["did"] = df["reporter_hispanic"] * df["post"]
df["quarter_str"] = df["quarter"].astype(str)

print("Regression observations:", f"{len(df):,}")
print("Incident clusters:", f"{df['incidentnum'].nunique():,}")


print()
print("STEP 8: Raw pre/post means")

means = df.groupby(["reporter_eth_group", "post"])["arrestee_hispanic"].agg(["mean", "count"]).reset_index()

print()
print(means.to_string(index=False))

h_pre = df[(df["reporter_hispanic"] == 1) & (df["post"] == 0)]["arrestee_hispanic"].mean()
h_post = df[(df["reporter_hispanic"] == 1) & (df["post"] == 1)]["arrestee_hispanic"].mean()
nh_pre = df[(df["reporter_hispanic"] == 0) & (df["post"] == 0)]["arrestee_hispanic"].mean()
nh_post = df[(df["reporter_hispanic"] == 0) & (df["post"] == 1)]["arrestee_hispanic"].mean()

raw_did = (h_post - h_pre) - (nh_post - nh_pre)

print()
print("Hispanic reporters, pre:", f"{100 * h_pre:.2f}%")
print("Hispanic reporters, post:", f"{100 * h_post:.2f}%")
print("Change:", f"{100 * (h_post - h_pre):+.2f} percentage points")

print()
print("Non-Hispanic reporters, pre:", f"{100 * nh_pre:.2f}%")
print("Non-Hispanic reporters, post:", f"{100 * nh_post:.2f}%")
print("Change:", f"{100 * (nh_post - nh_pre):+.2f} percentage points")

print()
print("Raw DiD:", f"{100 * raw_did:+.2f} percentage points")


print()
print("STEP 9: Arrestee-level DiD")

model = smf.ols("arrestee_hispanic ~ reporter_hispanic + did + C(quarter_str)", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["incidentnum"]})

beta = model.params["did"]
se = model.bse["did"]
p = model.pvalues["did"]
ci_low = model.conf_int().loc["did", 0]
ci_high = model.conf_int().loc["did", 1]

print()
print("Dependent variable: 1 if arrestee is Hispanic")
print("Unit: arrestee")
print("Quarter fixed effects: Yes")
print("SE clustered by incidentnum: Yes")
print()
print("DiD coefficient:", f"{beta:.4f}")
print("Standard error:", f"{se:.4f}")
print("p-value:", f"{p:.4f}")
print("95% CI:", f"[{ci_low:.4f}, {ci_high:.4f}]")
print("Effect in percentage points:", f"{100 * beta:+.2f}")

print()
print(model.summary())
print()

print("STEP 10: LaTeX table")

stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

mean_y = df["arrestee_hispanic"].mean()
nobs = int(model.nobs)
clusters = df["incidentnum"].nunique()

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Hispanic Composition of Arrestees by Reporter Ethnicity}}
\label{{tab:hispanic_arrestee_composition}}
\begin{{threeparttable}}
\begin{{tabular}}{{lc}}
\toprule
& Hispanic arrestee \\
\midrule
Hispanic reporter $\times$ Post & {beta:.3f}{stars} \\
& ({se:.3f}) \\
\midrule
Mean of dependent variable & {mean_y:.3f} \\
Observations & {nobs:,} \\
Incident clusters & {clusters:,} \\
Reporter-group fixed effects & Yes \\
Quarter fixed effects & Yes \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The unit of observation is an arrestee associated with a police incident reported between 2015Q4 and 2018Q4. The dependent variable equals one if the arrestee is classified as Hispanic and zero if classified as non-Hispanic. Hispanic status is based primarily on the race field, with arrestees reclassified as Hispanic whenever the ethnicity field reports ``Hispanic or Latino.'' Arrestees with unknown ethnicity are excluded. Hispanic reporter equals one for arrests associated with incidents reported by Hispanic complainants and zero for incidents reported by non-Hispanic complainants. Post equals one beginning in 2017Q1. All specifications include reporter-group and quarter fixed effects. Standard errors, clustered by incident number, are reported in parentheses. Multiple distinct arrestees associated with the same incident are retained. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)

print()
print("STEP 11: Interpretation")

if p < 0.05 and beta > 0:
    print("The Hispanic share of arrestees increased significantly more after 2017Q1 for Hispanic-reported incidents than for non-Hispanic-reported incidents.")
elif p < 0.05 and beta < 0:
    print("The Hispanic share of arrestees decreased significantly more after 2017Q1 for Hispanic-reported incidents than for non-Hispanic-reported incidents.")
else:
    print("There is no statistically significant differential post-2017Q1 change in the Hispanic share of arrestees by reporter ethnicity.")

print()
print("Done.")