# Downloads annual ACS tract populations by ethnicity for a Poisson analysis of serious-crime counts.
# Compares a count model with Poisson models using fixed-2016 and year-varying population offsets.

import os
import requests
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"
data_folder = os.path.join(root, "data")

panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

census_api_key = "756135cc3d0c25aa1b9abae3f4c39f515c2ef75f"

start_q = pd.Period("2015Q4", freq="Q")
end_q = pd.Period("2018Q4", freq="Q")
post_q = pd.Period("2017Q1", freq="Q")

acs_years = [2015, 2016, 2017, 2018]


def get_stars(p):
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def summarize_poisson(model):
    beta = model.params["did"]
    se_beta = model.bse["did"]
    p = model.pvalues["did"]

    irr = np.exp(beta)
    irr_se = irr * se_beta

    pct = 100 * (irr - 1)

    ci_beta_low = beta - 1.96 * se_beta
    ci_beta_high = beta + 1.96 * se_beta

    irr_low = np.exp(ci_beta_low)
    irr_high = np.exp(ci_beta_high)

    pct_low = 100 * (irr_low - 1)
    pct_high = 100 * (irr_high - 1)

    return {
        "beta": beta,
        "se_beta": se_beta,
        "p": p,
        "irr": irr,
        "irr_se": irr_se,
        "pct": pct,
        "pct_low": pct_low,
        "pct_high": pct_high,
        "stars": get_stars(p),
        "n": int(model.nobs)
    }


print("STEP 1: Load Serious-crime tract-quarter panel")

panel = pd.read_csv(
    panel_file,
    dtype={"tract_geoid": str},
    low_memory=False
)

required_cols = [
    "tract_geoid",
    "quarter",
    "eth_group",
    "outcome_group",
    "incident_count"
]

missing_cols = [x for x in required_cols if x not in panel.columns]

if missing_cols:
    raise ValueError("Missing columns: " + str(missing_cols))

panel["tract_geoid"] = panel["tract_geoid"].astype(str).str.zfill(11)
panel["quarter"] = pd.PeriodIndex(panel["quarter"].astype(str), freq="Q")

panel = panel[
    (panel["quarter"] >= start_q) &
    (panel["quarter"] <= end_q) &
    (panel["eth_group"].isin(["Hispanic", "Non-Hispanic"])) &
    (panel["outcome_group"] == "Serious")
].copy()

panel["year"] = panel["quarter"].dt.year
panel["quarter_str"] = panel["quarter"].astype(str)
panel["hispanic"] = (panel["eth_group"] == "Hispanic").astype(int)
panel["post"] = (panel["quarter"] >= post_q).astype(int)
panel["did"] = panel["hispanic"] * panel["post"]
panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

tracts = set(panel["tract_geoid"])

print("Observations:", f"{len(panel):,}")
print("Unique tracts:", f"{panel['tract_geoid'].nunique():,}")
print("Unique tract x ethnicity groups:", f"{panel['tract_eth_fe'].nunique():,}")
print("Quarter range:", panel["quarter"].min(), "to", panel["quarter"].max())


print()
print("STEP 2: Download ACS 5-year ethnic populations")

acs_frames = []

for year in acs_years:
    print()
    print("Downloading", year, "ACS 5-year")

    url = f"https://api.census.gov/data/{year}/acs/acs5"

    params = {
        "get": "NAME,B03003_001E,B03003_002E,B03003_003E",
        "for": "tract:*",
        "in": "state:48",
        "key": census_api_key
    }

    response = requests.get(url, params=params, timeout=120)

    print("Status:", response.status_code)

    if response.status_code != 200:
        print(response.text[:3000])
        raise RuntimeError(f"ACS {year} request failed.")

    data = response.json()

    acs = pd.DataFrame(data[1:], columns=data[0])

    acs["tract_geoid"] = (
        acs["state"].astype(str).str.zfill(2) +
        acs["county"].astype(str).str.zfill(3) +
        acs["tract"].astype(str).str.zfill(6)
    )

    acs["total_population"] = pd.to_numeric(acs["B03003_001E"], errors="coerce")
    acs["nonhispanic_population"] = pd.to_numeric(acs["B03003_002E"], errors="coerce")
    acs["hispanic_population"] = pd.to_numeric(acs["B03003_003E"], errors="coerce")
    acs["year"] = year

    acs = acs[acs["tract_geoid"].isin(tracts)].copy()

    acs["population_identity_difference"] = (
        acs["total_population"] -
        acs["hispanic_population"] -
        acs["nonhispanic_population"]
    )

    bad_identity = acs[
        acs["population_identity_difference"].abs() > 0.5
    ]

    print("Matched tracts:", f"{acs['tract_geoid'].nunique():,}")
    print("Population identity failures:", f"{len(bad_identity):,}")

    if len(bad_identity) > 0:
        raise ValueError(
            f"Population identity failed for ACS {year}."
        )

    acs_frames.append(acs)


acs_all = pd.concat(acs_frames, ignore_index=True)


print()
print("STEP 3: Reshape ACS population by ethnicity")

hispanic_pop = acs_all[
    ["tract_geoid", "year", "hispanic_population"]
].rename(
    columns={"hispanic_population": "population"}
)

hispanic_pop["eth_group"] = "Hispanic"

nonhispanic_pop = acs_all[
    ["tract_geoid", "year", "nonhispanic_population"]
].rename(
    columns={"nonhispanic_population": "population"}
)

nonhispanic_pop["eth_group"] = "Non-Hispanic"

population = pd.concat(
    [hispanic_pop, nonhispanic_pop],
    ignore_index=True
)

print("Tract x ethnicity x year population cells:", f"{len(population):,}")
print("Missing population:", f"{population['population'].isna().sum():,}")
print("Zero population:", f"{(population['population'] == 0).sum():,}")
print("Negative population:", f"{(population['population'] < 0).sum():,}")

print()
print("Population summary:")
print(
    population.groupby(
        ["year", "eth_group"]
    )["population"].agg(
        ["mean", "median", "min", "max"]
    ).round(1).to_string()
)


print()
print("STEP 4: Merge population onto Serious-crime panel")

df = panel.merge(
    population.rename(
        columns={"population": "population_year"}
    ),
    on=["tract_geoid", "eth_group", "year"],
    how="left",
    validate="many_to_one"
)

pop_2016 = population[
    population["year"] == 2016
][
    ["tract_geoid", "eth_group", "population"]
].rename(
    columns={"population": "population_2016"}
)

df = df.merge(
    pop_2016,
    on=["tract_geoid", "eth_group"],
    how="left",
    validate="many_to_one"
)

print("Missing annual population:", f"{df['population_year'].isna().sum():,}")
print("Missing 2016 population:", f"{df['population_2016'].isna().sum():,}")
print("Zero annual-population observations:", f"{(df['population_year'] == 0).sum():,}")
print("Zero fixed-population observations:", f"{(df['population_2016'] == 0).sum():,}")


print()
print("STEP 5: Construct common estimation sample")

df = df[
    df["population_year"].notna() &
    df["population_2016"].notna() &
    (df["population_year"] > 0) &
    (df["population_2016"] > 0)
].copy()

print("Observations after population restrictions:", f"{len(df):,}")
print("Tracts:", f"{df['tract_geoid'].nunique():,}")
print("Tract x ethnicity groups:", f"{df['tract_eth_fe'].nunique():,}")


print()
print("STEP 6: Identify all-zero outcome FE groups")

group_totals = (
    df.groupby("tract_eth_fe")["incident_count"]
    .sum()
)

all_zero_groups = set(
    group_totals[group_totals == 0].index
)

print("All-zero Serious-crime tract x ethnicity groups:", f"{len(all_zero_groups):,}")

df_ppml = df[
    ~df["tract_eth_fe"].isin(all_zero_groups)
].copy()

print("PPML estimation observations:", f"{len(df_ppml):,}")
print("PPML tracts:", f"{df_ppml['tract_geoid'].nunique():,}")
print("PPML tract x ethnicity groups:", f"{df_ppml['tract_eth_fe'].nunique():,}")

df_ppml["log_population_2016"] = np.log(df_ppml["population_2016"])
df_ppml["log_population_year"] = np.log(df_ppml["population_year"])


print()
print("STEP 7: Ordinary Poisson count model")

formula = (
    "incident_count ~ did + "
    "C(tract_eth_fe) + C(quarter_str)"
)

poisson_count = smf.glm(
    formula=formula,
    data=df_ppml,
    family=sm.families.Poisson()
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]},
    maxiter=500
)

r_count = summarize_poisson(poisson_count)

print("Converged:", poisson_count.converged)
print("Raw beta:", f"{r_count['beta']:.6f}")
print("Raw beta SE:", f"{r_count['se_beta']:.6f}")
print("IRR:", f"{r_count['irr']:.6f}")
print("IRR SE:", f"{r_count['irr_se']:.6f}")
print("Percentage change:", f"{r_count['pct']:.2f}%")
print("p-value:", f"{r_count['p']:.6f}")
print(
    "95% CI for percentage change:",
    f"[{r_count['pct_low']:.2f}%, {r_count['pct_high']:.2f}%]"
)
print("N:", f"{r_count['n']:,}")


print()
print("STEP 8: Fixed-2016 population-offset Poisson")

poisson_fixed_offset = smf.glm(
    formula=formula,
    data=df_ppml,
    family=sm.families.Poisson(),
    offset=df_ppml["log_population_2016"]
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]},
    maxiter=500
)

r_fixed = summarize_poisson(poisson_fixed_offset)

print("Converged:", poisson_fixed_offset.converged)
print("Raw beta:", f"{r_fixed['beta']:.6f}")
print("Raw beta SE:", f"{r_fixed['se_beta']:.6f}")
print("IRR:", f"{r_fixed['irr']:.6f}")
print("IRR SE:", f"{r_fixed['irr_se']:.6f}")
print("Percentage change:", f"{r_fixed['pct']:.2f}%")
print("p-value:", f"{r_fixed['p']:.6f}")
print("N:", f"{r_fixed['n']:,}")

print()
print(
    "Difference from ordinary Poisson beta:",
    f"{r_fixed['beta'] - r_count['beta']:+.10f}"
)

print(
    "A fixed population offset is constant within tract x ethnicity FE,",
    "so this estimate should be essentially identical to ordinary Poisson."
)


print()
print("STEP 9: Year-varying population-offset Poisson")

poisson_annual_offset = smf.glm(
    formula=formula,
    data=df_ppml,
    family=sm.families.Poisson(),
    offset=df_ppml["log_population_year"]
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]},
    maxiter=500
)

r_annual = summarize_poisson(poisson_annual_offset)

print("Converged:", poisson_annual_offset.converged)
print("Raw beta:", f"{r_annual['beta']:.6f}")
print("Raw beta SE:", f"{r_annual['se_beta']:.6f}")
print("IRR:", f"{r_annual['irr']:.6f}")
print("IRR SE:", f"{r_annual['irr_se']:.6f}")
print("Percentage change:", f"{r_annual['pct']:.2f}%")
print("p-value:", f"{r_annual['p']:.6f}")
print(
    "95% CI for percentage change:",
    f"[{r_annual['pct_low']:.2f}%, {r_annual['pct_high']:.2f}%]"
)
print("N:", f"{r_annual['n']:,}")


print()
print("STEP 10: Side-by-side comparison")

comparison = pd.DataFrame({
    "Specification": [
        "Poisson count",
        "Poisson + fixed 2016 population offset",
        "Poisson + year-varying population offset"
    ],
    "Beta": [
        r_count["beta"],
        r_fixed["beta"],
        r_annual["beta"]
    ],
    "SE_beta": [
        r_count["se_beta"],
        r_fixed["se_beta"],
        r_annual["se_beta"]
    ],
    "IRR": [
        r_count["irr"],
        r_fixed["irr"],
        r_annual["irr"]
    ],
    "Percent_change": [
        r_count["pct"],
        r_fixed["pct"],
        r_annual["pct"]
    ],
    "p_value": [
        r_count["p"],
        r_fixed["p"],
        r_annual["p"]
    ],
    "N": [
        r_count["n"],
        r_fixed["n"],
        r_annual["n"]
    ]
})

print()
print(
    comparison.to_string(
        index=False,
        formatters={
            "Beta": lambda x: f"{x:.6f}",
            "SE_beta": lambda x: f"{x:.6f}",
            "IRR": lambda x: f"{x:.6f}",
            "Percent_change": lambda x: f"{x:.2f}%",
            "p_value": lambda x: f"{x:.6f}"
        }
    )
)


print()
print("STEP 11: LaTeX table")

latex = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Poisson Estimates with Population Exposure}}
\label{{tab:poisson_population_offset}}
\begin{{threeparttable}}
\begin{{tabular}}{{lccc}}
\toprule
& (1) & (2) & (3) \\
& Poisson & Fixed Population & Year-Varying Population \\
& Count & Offset & Offset \\
\midrule
Hispanic $\times$ Post
& {r_count['irr']:.3f}{r_count['stars']}
& {r_fixed['irr']:.3f}{r_fixed['stars']}
& {r_annual['irr']:.3f}{r_annual['stars']} \\
& ({r_count['irr_se']:.3f})
& ({r_fixed['irr_se']:.3f})
& ({r_annual['irr_se']:.3f}) \\
\midrule
Implied pct. change
& {r_count['pct']:.2f}
& {r_fixed['pct']:.2f}
& {r_annual['pct']:.2f} \\
Observations
& {r_count['n']:,}
& {r_fixed['n']:,}
& {r_annual['n']:,} \\
Census-tract clusters
& {df_ppml['tract_geoid'].nunique():,}
& {df_ppml['tract_geoid'].nunique():,}
& {df_ppml['tract_geoid'].nunique():,} \\
Tract $\times$ ethnicity FE
& Yes & Yes & Yes \\
Quarter FE
& Yes & Yes & Yes \\
Population offset
& No & 2016 ACS & Annual ACS \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The dependent variable in all columns is the count of serious incidents reported by an ethnicity in a Census tract and quarter. Entries report incidence-rate ratios, $\exp(\hat{{\beta}})$, for Hispanic $\times$ Post. Column (1) estimates the standard Poisson count specification. Column (2) includes the log of the ethnic population from the 2012--2016 American Community Survey 5-year estimates as an exposure offset. Because this population measure is constant within tract-by-ethnicity groups, it is absorbed by the tract-by-ethnicity fixed effects and therefore does not alter the treatment coefficient. Column (3) instead uses the log of the corresponding annual ACS 5-year ethnic-population estimate as an offset: the 2011--2015 ACS for 2015, 2012--2016 ACS for 2016, 2013--2017 ACS for 2017, and 2014--2018 ACS for 2018. The coefficient in column (3) therefore measures the post-2017 Hispanic-relative change in the rate of reported serious incidents per resident. Standard errors, clustered by Census tract, are reported in parentheses and transformed to the incidence-rate-ratio scale using the delta method. Tract-by-ethnicity groups with zero serious incidents in every sample quarter are omitted from the Poisson estimation. Cells with non-positive population denominators are also excluded. Post equals one beginning in 2017Q1. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex)

print()
print("Done.")