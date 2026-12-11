# Downloads 2016 ACS tract populations by ethnicity and merges them with reported serious-crime counts.
# Constructs reported incidents per 100 residents and estimates a tract-quarter DiD in rate levels.

import os
import requests
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"
data_folder = os.path.join(root, "data")

panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

census_api_key = ""

acs_year = 2016
start_q = pd.Period("2015Q4", freq="Q")
end_q = pd.Period("2018Q4", freq="Q")
post_q = pd.Period("2017Q1", freq="Q")

print("STEP 1: Read tract-quarter panel")

panel = pd.read_csv(panel_file, dtype={"tract_geoid": str}, low_memory=False)

required_cols = ["tract_geoid", "quarter", "eth_group", "outcome_group", "incident_count"]
missing_cols = [c for c in required_cols if c not in panel.columns]

if missing_cols:
    raise ValueError("Missing panel columns: " + str(missing_cols))

panel["tract_geoid"] = panel["tract_geoid"].astype(str).str.zfill(11)
panel["quarter"] = pd.PeriodIndex(panel["quarter"].astype(str), freq="Q")

panel = panel[(panel["quarter"] >= start_q) & (panel["quarter"] <= end_q)].copy()
panel = panel[panel["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()

print("Panel rows:", f"{len(panel):,}")
print("Unique tracts:", f"{panel['tract_geoid'].nunique():,}")
print("Quarter range:", panel["quarter"].min(), "to", panel["quarter"].max())

tracts = set(panel["tract_geoid"])

if len(tracts) != 391:
    print("WARNING: Expected 391 tracts but found", len(tracts))


print()
print("STEP 2: Download 2016 ACS 5-year Hispanic and non-Hispanic populations")

if census_api_key == "PUT_YOUR_CENSUS_API_KEY_HERE":
    raise ValueError("Enter your Census API key in census_api_key before running the script.")

url = f"https://api.census.gov/data/{acs_year}/acs/acs5"

params = {
    "get": "NAME,B03003_001E,B03003_002E,B03003_003E",
    "for": "tract:*",
    "in": "state:48",
    "key": census_api_key
}

response = requests.get(url, params=params, timeout=120)

print("Census API status code:", response.status_code)

if response.status_code != 200:
    print()
    print("Census API returned an error:")
    print(response.text[:3000])
    raise RuntimeError("Census API request failed.")

try:
    data = response.json()
except Exception:
    print()
    print("Census API response was not valid JSON:")
    print(response.text[:3000])
    raise

if len(data) < 2:
    raise ValueError("Census API returned no tract observations.")

acs = pd.DataFrame(data[1:], columns=data[0])

print("Texas ACS tract rows downloaded:", f"{len(acs):,}")
print("ACS columns:")
print(acs.columns.tolist())

required_acs_cols = ["state", "county", "tract", "B03003_001E", "B03003_002E", "B03003_003E"]
missing_acs_cols = [c for c in required_acs_cols if c not in acs.columns]

if missing_acs_cols:
    raise ValueError("Missing expected ACS columns: " + str(missing_acs_cols))

acs["tract_geoid"] = acs["state"].astype(str).str.zfill(2) + acs["county"].astype(str).str.zfill(3) + acs["tract"].astype(str).str.zfill(6)

acs["total_population"] = pd.to_numeric(acs["B03003_001E"], errors="coerce")
acs["nonhispanic_population"] = pd.to_numeric(acs["B03003_002E"], errors="coerce")
acs["hispanic_population"] = pd.to_numeric(acs["B03003_003E"], errors="coerce")

acs = acs[acs["tract_geoid"].isin(tracts)].copy()

print()
print("ACS tracts matched to analysis sample:", f"{acs['tract_geoid'].nunique():,}")

missing_tracts = sorted(tracts - set(acs["tract_geoid"]))

if missing_tracts:
    print()
    print("WARNING: Analysis tracts missing from 2016 ACS:")
    for geoid in missing_tracts:
        print(geoid)

print()
print("Population summary for matched tracts:")
print(acs[["total_population", "hispanic_population", "nonhispanic_population"]].describe().round(1).to_string())


print()
print("STEP 3: Check ACS population identities")

acs["ethnicity_sum"] = acs["hispanic_population"] + acs["nonhispanic_population"]
acs["population_difference"] = acs["total_population"] - acs["ethnicity_sum"]

bad_identity = acs[acs["population_difference"].abs() > 0.5]

print("Tracts where Hispanic + Non-Hispanic does not equal total:", f"{len(bad_identity):,}")

if len(bad_identity) > 0:
    print(bad_identity[["tract_geoid", "total_population", "hispanic_population", "nonhispanic_population", "population_difference"]].head(20).to_string(index=False))


print()
print("STEP 4: Reshape ACS population by ethnicity")

hisp_pop = acs[["tract_geoid", "hispanic_population"]].rename(columns={"hispanic_population": "population"})
hisp_pop["eth_group"] = "Hispanic"

nonhisp_pop = acs[["tract_geoid", "nonhispanic_population"]].rename(columns={"nonhispanic_population": "population"})
nonhisp_pop["eth_group"] = "Non-Hispanic"

pop = pd.concat([hisp_pop, nonhisp_pop], ignore_index=True)

print("Tract-ethnicity population rows:", f"{len(pop):,}")
print("Unique tracts:", f"{pop['tract_geoid'].nunique():,}")
print("Missing population values:", f"{pop['population'].isna().sum():,}")
print("Zero population cells:", f"{(pop['population'] == 0).sum():,}")
print("Negative population cells:", f"{(pop['population'] < 0).sum():,}")

bad_pop = pop[pop["population"].isna() | (pop["population"] <= 0)]

if len(bad_pop) > 0:
    print()
    print("Tract-ethnicity cells with missing or non-positive population:")
    print(bad_pop.to_string(index=False))


print()
print("STEP 5: Build Serious-crime rate panel")

df = panel[panel["outcome_group"] == "Serious"].copy()

print("Serious panel observations before ACS merge:", f"{len(df):,}")
print("Expected balanced-panel observations:", f"{391 * 13 * 2:,}")

df = df.merge(pop, on=["tract_geoid", "eth_group"], how="left", validate="many_to_one")

print("Missing population observations after merge:", f"{df['population'].isna().sum():,}")
print("Observations with zero population:", f"{(df['population'] == 0).sum():,}")

missing_population_rows = df[df["population"].isna()]

if len(missing_population_rows) > 0:
    print()
    print("Tracts with unmatched population:")
    print(sorted(missing_population_rows["tract_geoid"].unique().tolist()))

df = df[df["population"].notna() & (df["population"] > 0)].copy()

print("Regression observations after population restrictions:", f"{len(df):,}")
print("Unique tracts remaining:", f"{df['tract_geoid'].nunique():,}")
print("Unique tract-ethnicity groups remaining:", f"{df[['tract_geoid', 'eth_group']].drop_duplicates().shape[0]:,}")


print()
print("STEP 6: Construct reported serious-crime rate")

df["reported_crime_rate"] = 100 * df["incident_count"] / df["population"]

df["hispanic"] = (df["eth_group"] == "Hispanic").astype(int)
df["post"] = (df["quarter"] >= post_q).astype(int)
df["did"] = df["hispanic"] * df["post"]

df["quarter_str"] = df["quarter"].astype(str)
df["tract_eth_fe"] = df["tract_geoid"] + "_" + df["eth_group"]

print("Rate definition: 100 x serious incident count / ethnic population")
print()

print("Overall rate summary:")
print(df["reported_crime_rate"].describe().round(4).to_string())

print()
print("Rate summary by ethnicity:")
print(df.groupby("eth_group")["reported_crime_rate"].agg(["mean", "median", "std", "min", "max", "count"]).round(4).to_string())

print()
print("Population summary by ethnicity:")
print(df.groupby("eth_group")["population"].agg(["mean", "median", "min", "max"]).round(1).to_string())


print()
print("STEP 7: Raw pre/post reported crime rates")

raw_means = df.groupby(["eth_group", "post"])["reported_crime_rate"].agg(["mean", "count"]).reset_index()

print(raw_means.to_string(index=False))

h_pre = df[(df["hispanic"] == 1) & (df["post"] == 0)]["reported_crime_rate"].mean()
h_post = df[(df["hispanic"] == 1) & (df["post"] == 1)]["reported_crime_rate"].mean()
nh_pre = df[(df["hispanic"] == 0) & (df["post"] == 0)]["reported_crime_rate"].mean()
nh_post = df[(df["hispanic"] == 0) & (df["post"] == 1)]["reported_crime_rate"].mean()

raw_h_change = h_post - h_pre
raw_nh_change = nh_post - nh_pre
raw_did = raw_h_change - raw_nh_change

print()
print("Hispanic pre:", f"{h_pre:.4f}")
print("Hispanic post:", f"{h_post:.4f}")
print("Hispanic change:", f"{raw_h_change:+.4f}")

print()
print("Non-Hispanic pre:", f"{nh_pre:.4f}")
print("Non-Hispanic post:", f"{nh_post:.4f}")
print("Non-Hispanic change:", f"{raw_nh_change:+.4f}")

print()
print("Raw DiD:", f"{raw_did:+.4f}")


print()
print("STEP 8: Run reported-crime-rate DiD")

formula = "reported_crime_rate ~ did + C(tract_eth_fe) + C(quarter_str)"

model = smf.ols(formula=formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["tract_geoid"]})

coef = model.params["did"]
se = model.bse["did"]
p_value = model.pvalues["did"]
t_stat = model.tvalues["did"]
ci_low = model.conf_int().loc["did", 0]
ci_high = model.conf_int().loc["did", 1]

if p_value < 0.01:
    stars = "***"
elif p_value < 0.05:
    stars = "**"
elif p_value < 0.10:
    stars = "*"
else:
    stars = ""

mean_y = df["reported_crime_rate"].mean()
n = int(model.nobs)
clusters = df["tract_geoid"].nunique()
r_squared = model.rsquared

print()
print("Dependent variable: reported serious-crime rate per 100 residents")
print("Coefficient on Hispanic x Post:", f"{coef:.6f}")
print("Standard error:", f"{se:.6f}")
print("t-statistic:", f"{t_stat:.6f}")
print("p-value:", f"{p_value:.6f}")
print("95% CI:", f"[{ci_low:.6f}, {ci_high:.6f}]")
print("Mean of outcome:", f"{mean_y:.6f}")
print("Observations:", f"{n:,}")
print("Census-tract clusters:", f"{clusters:,}")
print("R-squared:", f"{r_squared:.6f}")

print()
print("Coefficient as a percentage of the overall mean:", f"{100 * coef / mean_y:.2f}%")

if h_pre != 0:
    print("Coefficient as a percentage of the pre-period Hispanic mean:", f"{100 * coef / h_pre:.2f}%")

print()
print(model.summary())


print()
print("STEP 9: Interpretation diagnostics")

print("The coefficient is measured in serious reports per 100 residents.")

if coef < 0:
    print(f"The point estimate implies a relative decline of {abs(coef):.4f} serious reports per 100 residents.")
else:
    print(f"The point estimate implies a relative increase of {coef:.4f} serious reports per 100 residents.")

print("This coefficient is not itself a percentage change because the dependent variable is a rate in levels.")


print()
print("STEP 10: LaTeX table")

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Effect of Secure Communities on the Reported Serious-Crime Rate}}
\label{{tab:reported_crime_rate}}
\begin{{threeparttable}}
\begin{{tabular}}{{lc}}
\toprule
& Reported serious-crime rate \\
& (1) \\
\midrule
Hispanic $\times$ Post & {coef:.3f}{stars} \\
& ({se:.3f}) \\
\midrule
Mean of outcome & {mean_y:.3f} \\
Observations & {n:,} \\
Census-tract clusters & {clusters:,} \\
Tract $\times$ ethnicity FE & Yes \\
Quarter FE & Yes \\
$R^2$ & {r_squared:.3f} \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The unit of observation is ethnicity-by-Census-tract-by-quarter. The dependent variable is the number of serious incidents reported by an ethnicity in a tract and quarter divided by the population of that ethnicity in the tract, multiplied by 100. Hispanic and non-Hispanic tract populations are measured using the 2012--2016 American Community Survey 5-year estimates and are held fixed over the sample period. Hispanic $\times$ Post is the interaction between an indicator for Hispanic complainants and an indicator equal to one beginning in 2017Q1. The specification includes tract-by-ethnicity and quarter fixed effects. Standard errors are clustered by Census tract. The sample covers 2015Q4 through 2018Q4. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)

print()
print("Done.")