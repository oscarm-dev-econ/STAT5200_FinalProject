# Collapses linked arrests to one observation per incident with any classified Hispanic arrestee.
# Estimates a DiD for this incident-level outcome using quarter fixed effects and tract-clustered errors.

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

inc = pd.read_csv(incident_file, dtype={"incidentnum": str, "tract_geoid": str}, low_memory=False)

required_incident_cols = ["incidentnum", "quarter", "eth_group", "tract_geoid"]
missing_incident_cols = [c for c in required_incident_cols if c not in inc.columns]

if missing_incident_cols:
    raise ValueError("Missing incident-level columns: " + str(missing_incident_cols))

inc["incidentnum"] = inc["incidentnum"].apply(clean_incidentnum)
inc["quarter"] = pd.PeriodIndex(inc["quarter"].astype(str), freq="Q")

print("Incident rows:", f"{len(inc):,}")
print("Unique incidentnums:", f"{inc['incidentnum'].nunique():,}")
print("Quarter range:", inc["quarter"].min(), "to", inc["quarter"].max())

if inc["incidentnum"].duplicated().any():
    raise ValueError("Incident-level file contains duplicate incidentnum values.")

if inc["quarter"].min() > start_q or inc["quarter"].max() < end_q:
    raise ValueError("Incident-level file does not cover 2015Q4-2018Q4.")

inc = inc[(inc["quarter"] >= start_q) & (inc["quarter"] <= end_q)].copy()
inc = inc[inc["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()

incident_lookup = inc[["incidentnum", "quarter", "eth_group", "tract_geoid"]].rename(columns={"eth_group": "reporter_eth_group"})

print("Incidents in analysis period:", f"{len(incident_lookup):,}")
print("Hispanic-reported incidents:", f"{(incident_lookup['reporter_eth_group'] == 'Hispanic').sum():,}")
print("Non-Hispanic-reported incidents:", f"{(incident_lookup['reporter_eth_group'] == 'Non-Hispanic').sum():,}")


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
        print("First conflicting arrestnumbers:")
        print(conflicts.head(30).to_string())
        raise ValueError("Duplicate arrestnumbers contain conflicting information.")

    print("All duplicate arrestnumbers are internally consistent.")

arrests_with_number = arrests[has_number].drop_duplicates(subset=["arrestnumber"]).copy()
arrests_without_number = arrests[~has_number].drop_duplicates().copy()
arrests = pd.concat([arrests_with_number, arrests_without_number], ignore_index=True)

print("Arrest records after duplicate handling:", f"{len(arrests):,}")


print()
print("STEP 4: Restrict arrests to relevant dates")

arrests = arrests[arrests["ararrestdate"].notna()].copy()
arrests["arrest_quarter"] = arrests["ararrestdate"].dt.to_period("Q")
arrests = arrests[(arrests["arrest_quarter"] >= start_q) & (arrests["arrest_quarter"] <= end_q)].copy()

print("Arrest records from 2015Q4-2018Q4:", f"{len(arrests):,}")
print("Unique incidentnums:", f"{arrests['incidentnum'].nunique():,}")


print()
print("STEP 5: Classify arrestee ethnicity")

arrests["arrestee_eth_group"] = arrests.apply(lambda r: classify_arrestee(r["race"], r["ethnic"]), axis=1)
arrests["arrestee_hispanic"] = np.where(arrests["arrestee_eth_group"] == "Hispanic", 1, np.where(arrests["arrestee_eth_group"] == "Non-Hispanic", 0, np.nan))

print(arrests["arrestee_eth_group"].value_counts(dropna=False).to_string())


print()
print("STEP 6: Match arrests to reported incidents")

matched = arrests.merge(incident_lookup, on="incidentnum", how="inner", validate="many_to_one")

print("Matched arrest records:", f"{len(matched):,}")
print("Unique matched incidents:", f"{matched['incidentnum'].nunique():,}")

arrests_per_incident = matched.groupby("incidentnum").size()

print("Incidents with more than one arrestee:", f"{(arrests_per_incident > 1).sum():,}")
print("Maximum arrestees attached to one incident:", f"{arrests_per_incident.max():,}")

print()
print("Distribution of arrestees per incident:")
print(arrests_per_incident.value_counts().sort_index().to_string())


print()
print("STEP 7: Check whether arrests for one incident span multiple quarters")

quarter_check = matched.groupby("incidentnum")["arrest_quarter"].nunique()
cross_quarter_incidents = quarter_check[quarter_check > 1]

print("Incidents with arrests occurring in more than one quarter:", f"{len(cross_quarter_incidents):,}")

if len(cross_quarter_incidents) > 0:
    print()
    print("These incidents are still assigned to the quarter in which the incident was reported.")
    print("First examples:")
    print(matched[matched["incidentnum"].isin(cross_quarter_incidents.index)].sort_values(["incidentnum", "ararrestdate"])[["incidentnum", "quarter", "arrest_quarter", "arrestnumber"]].head(30).to_string(index=False))


print()
print("STEP 8: Collapse to one observation per incident")

classified = matched[matched["arrestee_eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()

incident_arrests = classified.groupby("incidentnum").agg(any_hispanic_arrestee=("arrestee_hispanic", "max"), num_classified_arrestees=("arrestee_hispanic", "size"), num_hispanic_arrestees=("arrestee_hispanic", "sum")).reset_index()

unknown_counts = matched.groupby("incidentnum")["arrestee_eth_group"].apply(lambda x: (x == "Unknown").sum()).rename("num_unknown_arrestees").reset_index()

incident_arrests = incident_arrests.merge(unknown_counts, on="incidentnum", how="left")
incident_df = incident_arrests.merge(incident_lookup, on="incidentnum", how="left", validate="one_to_one")

incident_df["any_hispanic_arrestee"] = incident_df["any_hispanic_arrestee"].astype(int)
incident_df["num_hispanic_arrestees"] = incident_df["num_hispanic_arrestees"].astype(int)
incident_df["num_unknown_arrestees"] = incident_df["num_unknown_arrestees"].fillna(0).astype(int)

print("Incident-level regression observations:", f"{len(incident_df):,}")
print("Incidents with at least one Hispanic arrestee:", f"{incident_df['any_hispanic_arrestee'].sum():,}")
print("Incidents with no Hispanic arrestee:", f"{(incident_df['any_hispanic_arrestee'] == 0).sum():,}")
print("Incidents containing an unknown-ethnicity arrestee:", f"{(incident_df['num_unknown_arrestees'] > 0).sum():,}")
print("Mean outcome:", f"{incident_df['any_hispanic_arrestee'].mean():.4f}")

if incident_df["incidentnum"].duplicated().any():
    raise ValueError("Collapse failed: incident-level analysis file contains duplicate incidentnums.")


print()
print("STEP 9: Construct DiD variables")

incident_df["reporter_hispanic"] = (incident_df["reporter_eth_group"] == "Hispanic").astype(int)
incident_df["post"] = (incident_df["quarter"] >= treat_q).astype(int)
incident_df["did"] = incident_df["reporter_hispanic"] * incident_df["post"]
incident_df["quarter_str"] = incident_df["quarter"].astype(str)

print("Observations:", f"{len(incident_df):,}")
print("Census-tract clusters:", f"{incident_df['tract_geoid'].nunique():,}")


print()
print("STEP 10: Raw pre/post means")

means = incident_df.groupby(["reporter_eth_group", "post"])["any_hispanic_arrestee"].agg(["mean", "count"]).reset_index()

print()
print(means.to_string(index=False))

h_pre = incident_df[(incident_df["reporter_hispanic"] == 1) & (incident_df["post"] == 0)]["any_hispanic_arrestee"].mean()
h_post = incident_df[(incident_df["reporter_hispanic"] == 1) & (incident_df["post"] == 1)]["any_hispanic_arrestee"].mean()
nh_pre = incident_df[(incident_df["reporter_hispanic"] == 0) & (incident_df["post"] == 0)]["any_hispanic_arrestee"].mean()
nh_post = incident_df[(incident_df["reporter_hispanic"] == 0) & (incident_df["post"] == 1)]["any_hispanic_arrestee"].mean()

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
print("STEP 11: Incident-level DiD")

model = smf.ols("any_hispanic_arrestee ~ reporter_hispanic + did + C(quarter_str)", data=incident_df).fit(cov_type="cluster", cov_kwds={"groups": incident_df["tract_geoid"]})

beta = model.params["did"]
se = model.bse["did"]
p = model.pvalues["did"]
ci_low = model.conf_int().loc["did", 0]
ci_high = model.conf_int().loc["did", 1]

print()
print("Dependent variable: 1 if incident has at least one Hispanic arrestee")
print("Unit: incident with at least one classified arrestee")
print("Reporter-group effect: Yes")
print("Quarter fixed effects: Yes")
print("SE clustered by census tract: Yes")

print()
print("DiD coefficient:", f"{beta:.4f}")
print("Standard error:", f"{se:.4f}")
print("p-value:", f"{p:.4f}")
print("95% CI:", f"[{ci_low:.4f}, {ci_high:.4f}]")
print("Effect in percentage points:", f"{100 * beta:+.2f}")

print()
print(model.summary())


print()
print("STEP 12: LaTeX table")

stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

mean_y = incident_df["any_hispanic_arrestee"].mean()
nobs = int(model.nobs)
clusters = incident_df["tract_geoid"].nunique()

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Hispanic Composition of Arrestees: Incident-Level Robustness}}
\label{{tab:hispanic_arrestee_incident_robustness}}
\begin{{threeparttable}}
\begin{{tabular}}{{lc}}
\toprule
& At least one Hispanic arrestee \\
\midrule
Hispanic reporter $\times$ Post & {beta:.3f}{stars} \\
& ({se:.3f}) \\
\midrule
Mean of dependent variable & {mean_y:.3f} \\
Observations & {nobs:,} \\
Census-tract clusters & {clusters:,} \\
Reporter-group effect & Yes \\
Quarter fixed effects & Yes \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The unit of observation is a reported police incident with at least one classified arrestee. The sample covers incidents reported from 2015Q4 through 2018Q4. The dependent variable equals one if at least one arrestee associated with the incident is classified as Hispanic and zero otherwise. Hispanic status is based primarily on the race field, with an arrestee classified as Hispanic whenever the ethnicity field reports ``Hispanic or Latino.'' Arrestees whose ethnicity cannot be classified are not used to determine the dependent variable. Hispanic reporter equals one for incidents reported by Hispanic complainants and zero for incidents reported by non-Hispanic complainants. Post equals one beginning in 2017Q1. The specification includes reporter-group and quarter effects. Standard errors are clustered by census tract. Multiple arrestees associated with the same incident are collapsed to a single incident-level observation. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)


print()
print("STEP 13: Interpretation")

if p < 0.05 and beta > 0:
    print("Incidents reported by Hispanics became significantly more likely, relative to incidents reported by non-Hispanics, to have at least one Hispanic arrestee after 2017Q1.")
elif p < 0.05 and beta < 0:
    print("Incidents reported by Hispanics became significantly less likely, relative to incidents reported by non-Hispanics, to have at least one Hispanic arrestee after 2017Q1.")
else:
    print("There is no statistically significant differential post-2017Q1 change in the probability that an incident has at least one Hispanic arrestee.")

print()
print("Done.")