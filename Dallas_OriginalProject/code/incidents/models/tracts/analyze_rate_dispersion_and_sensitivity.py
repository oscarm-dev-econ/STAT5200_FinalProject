# Examines how small ethnicity-specific tract populations affect the dispersion of reported-crime rates.
# Compares rate OLS, count OLS, and population-offset Poisson estimates and plots sensitivity results.

import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"
panel_file = os.path.join(root, "data", "dallas_police_incidents_tract_quarter_panel.csv")

figure_folder = os.path.join(root, "figures", "robustness")
os.makedirs(figure_folder, exist_ok=True)

census_api_key = "756135cc3d0c25aa1b9abae3f4c39f515c2ef75f"

start_q = pd.Period("2015Q4", freq="Q")
end_q = pd.Period("2018Q4", freq="Q")
post_q = pd.Period("2017Q1", freq="Q")

acs_years = [2015, 2016, 2017, 2018]


def stars(p):
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10
})


print("STEP 1: Load Serious-crime tract-quarter panel")

panel = pd.read_csv(panel_file, dtype={"tract_geoid": str}, low_memory=False)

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
print("STEP 2: Download year-specific ACS populations")

acs_frames = []

for year in acs_years:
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

    acs["identity_difference"] = (
        acs["total_population"] -
        acs["hispanic_population"] -
        acs["nonhispanic_population"]
    )

    bad_identity = acs[acs["identity_difference"].abs() > 0.5]

    print("Matched tracts:", f"{acs['tract_geoid'].nunique():,}")
    print("Population identity failures:", f"{len(bad_identity):,}")

    if len(bad_identity) > 0:
        raise ValueError(f"Population identity failed for ACS {year}.")

    acs_frames.append(acs)

acs_all = pd.concat(acs_frames, ignore_index=True)


print()
print("STEP 3: Reshape population by ethnicity")

hispanic_pop = acs_all[
    ["tract_geoid", "year", "hispanic_population"]
].rename(columns={"hispanic_population": "population_year"})

hispanic_pop["eth_group"] = "Hispanic"

nonhispanic_pop = acs_all[
    ["tract_geoid", "year", "nonhispanic_population"]
].rename(columns={"nonhispanic_population": "population_year"})

nonhispanic_pop["eth_group"] = "Non-Hispanic"

population = pd.concat([hispanic_pop, nonhispanic_pop], ignore_index=True)

pop_2016 = population[
    population["year"] == 2016
][
    ["tract_geoid", "eth_group", "population_year"]
].rename(columns={"population_year": "population_2016"})

print("Population cells:", f"{len(population):,}")
print("Zero annual populations:", f"{(population['population_year'] == 0).sum():,}")


print()
print("STEP 4: Merge population onto panel")

df = panel.merge(
    population,
    on=["tract_geoid", "eth_group", "year"],
    how="left",
    validate="many_to_one"
)

df = df.merge(
    pop_2016,
    on=["tract_geoid", "eth_group"],
    how="left",
    validate="many_to_one"
)

print("Missing annual population:", f"{df['population_year'].isna().sum():,}")
print("Missing 2016 population:", f"{df['population_2016'].isna().sum():,}")


print()
print("STEP 5: Construct exact common PPML sample")

df = df[
    df["population_year"].notna() &
    df["population_2016"].notna() &
    (df["population_year"] > 0) &
    (df["population_2016"] > 0)
].copy()

group_totals = df.groupby("tract_eth_fe")["incident_count"].sum()
all_zero_groups = set(group_totals[group_totals == 0].index)

df_ppml = df[
    ~df["tract_eth_fe"].isin(all_zero_groups)
].copy()

df_ppml["rate_per_100"] = 100 * df_ppml["incident_count"] / df_ppml["population_year"]
df_ppml["log_population_year"] = np.log(df_ppml["population_year"])
df_ppml["one_incident_rate_change"] = 100 / df_ppml["population_year"]

print("All-zero tract x ethnicity groups removed:", f"{len(all_zero_groups):,}")
print("Common estimation sample:", f"{len(df_ppml):,}")
print("Tracts:", f"{df_ppml['tract_geoid'].nunique():,}")
print("Tract x ethnicity groups:", f"{df_ppml['tract_eth_fe'].nunique():,}")


print()
print("=" * 80)
print("DIAGNOSTIC 1: RATE DISPERSION BY POPULATION DENOMINATOR")
print("=" * 80)

bin_edges = [0, 50, 100, 250, 500, 1000, 2500, 5000, np.inf]

bin_labels = [
    "1–49",
    "50–99",
    "100–249",
    "250–499",
    "500–999",
    "1,000–2,499",
    "2,500–4,999",
    "5,000+"
]

df_ppml["population_bin"] = pd.cut(
    df_ppml["population_year"],
    bins=bin_edges,
    labels=bin_labels,
    right=False
)

rate_noise = df_ppml.groupby("population_bin", observed=True).agg(
    observations=("rate_per_100", "size"),
    mean_population=("population_year", "mean"),
    mean_rate=("rate_per_100", "mean"),
    median_rate=("rate_per_100", "median"),
    sd_rate=("rate_per_100", "std"),
    p95_rate=("rate_per_100", lambda x: x.quantile(.95)),
    p99_rate=("rate_per_100", lambda x: x.quantile(.99))
).reset_index()

print()
print(rate_noise.round(3).to_string(index=False))


print()
print("STEP 6: Create rate-dispersion figure")

fig, ax = plt.subplots(figsize=(7.2, 4.6))

x = np.arange(len(rate_noise))

ax.plot(
    x,
    rate_noise["sd_rate"],
    marker="o",
    linewidth=1.5
)

ax.set_xticks(x)
ax.set_xticklabels(rate_noise["population_bin"])
ax.set_xlabel("Ethnicity-specific tract population")
ax.set_ylabel("SD of serious-crime reports per 100 residents")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

dispersion_png = os.path.join(
    figure_folder,
    "serious_rate_dispersion_by_population.png"
)

dispersion_pdf = os.path.join(
    figure_folder,
    "serious_rate_dispersion_by_population.pdf"
)

fig.savefig(
    dispersion_png,
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    dispersion_pdf,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:")
print(dispersion_png)
print(dispersion_pdf)


print()
print("=" * 80)
print("DIAGNOSTIC 2: SAME-SAMPLE RATE REGRESSIONS")
print("=" * 80)

rate_formula = (
    "rate_per_100 ~ did + "
    "C(tract_eth_fe) + C(quarter_str)"
)

count_formula = (
    "incident_count ~ did + "
    "C(tract_eth_fe) + C(quarter_str)"
)

ols_rate = smf.ols(
    rate_formula,
    data=df_ppml
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]}
)

wls_rate = smf.wls(
    rate_formula,
    data=df_ppml,
    weights=df_ppml["population_year"]
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]}
)

poisson_offset = smf.glm(
    formula=count_formula,
    data=df_ppml,
    family=sm.families.Poisson(),
    offset=df_ppml["log_population_year"]
).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_ppml["tract_geoid"]},
    maxiter=500
)

ols_beta = ols_rate.params["did"]
ols_se = ols_rate.bse["did"]
ols_p = ols_rate.pvalues["did"]

wls_beta = wls_rate.params["did"]
wls_se = wls_rate.bse["did"]
wls_p = wls_rate.pvalues["did"]

poisson_beta = poisson_offset.params["did"]
poisson_beta_se = poisson_offset.bse["did"]
poisson_p = poisson_offset.pvalues["did"]

poisson_irr = np.exp(poisson_beta)
poisson_irr_se = poisson_irr * poisson_beta_se
poisson_pct = 100 * (poisson_irr - 1)

print()
print("Unweighted rate OLS")
print("Beta:", f"{ols_beta:.6f}")
print("SE:", f"{ols_se:.6f}")
print("p-value:", f"{ols_p:.6f}")
print("N:", f"{int(ols_rate.nobs):,}")

print()
print("Population-weighted rate WLS")
print("Beta:", f"{wls_beta:.6f}")
print("SE:", f"{wls_se:.6f}")
print("p-value:", f"{wls_p:.6f}")
print("N:", f"{int(wls_rate.nobs):,}")

print()
print("Year-varying population-offset Poisson")
print("Beta:", f"{poisson_beta:.6f}")
print("Beta SE:", f"{poisson_beta_se:.6f}")
print("IRR:", f"{poisson_irr:.6f}")
print("IRR SE:", f"{poisson_irr_se:.6f}")
print("Implied percentage change:", f"{poisson_pct:.2f}%")
print("p-value:", f"{poisson_p:.6f}")
print("N:", f"{int(poisson_offset.nobs):,}")


print()
print("=" * 80)
print("DIAGNOSTIC 3: RATE ESTIMATE BY MINIMUM POPULATION CUTOFF")
print("=" * 80)

cutoffs = [0, 50, 100, 250, 500, 1000]

cutoff_results = []

for cutoff in cutoffs:
    temp = df_ppml[
        df_ppml["population_year"] > cutoff
    ].copy()

    model = smf.ols(
        rate_formula,
        data=temp
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": temp["tract_geoid"]}
    )

    cutoff_results.append({
        "cutoff": cutoff,
        "beta": model.params["did"],
        "se": model.bse["did"],
        "lower": model.params["did"] - 1.96 * model.bse["did"],
        "upper": model.params["did"] + 1.96 * model.bse["did"],
        "p": model.pvalues["did"],
        "n": int(model.nobs),
        "clusters": temp["tract_geoid"].nunique()
    })

cutoff_df = pd.DataFrame(cutoff_results)

print()
print(
    cutoff_df.to_string(
        index=False,
        formatters={
            "beta": lambda x: f"{x:.6f}",
            "se": lambda x: f"{x:.6f}",
            "lower": lambda x: f"{x:.6f}",
            "upper": lambda x: f"{x:.6f}",
            "p": lambda x: f"{x:.6f}"
        }
    )
)


print()
print("STEP 7: Create population-cutoff sensitivity figure")

fig, ax = plt.subplots(figsize=(6.8, 4.6))

x = np.arange(len(cutoff_df))

ax.errorbar(
    x,
    cutoff_df["beta"],
    yerr=1.96 * cutoff_df["se"],
    fmt="o",
    capsize=3,
    linewidth=1.2
)

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(
    ["None", ">50", ">100", ">250", ">500", ">1,000"]
)

ax.set_xlabel("Minimum ethnicity-specific tract population")
ax.set_ylabel("Hispanic × Post coefficient")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

cutoff_png = os.path.join(
    figure_folder,
    "serious_rate_population_cutoff_sensitivity.png"
)

cutoff_pdf = os.path.join(
    figure_folder,
    "serious_rate_population_cutoff_sensitivity.pdf"
)

fig.savefig(
    cutoff_png,
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    cutoff_pdf,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:")
print(cutoff_png)
print(cutoff_pdf)


print()
print("=" * 80)
print("LATEX TABLE: SAME-SAMPLE POPULATION-RATE DIAGNOSTICS")
print("=" * 80)

latex = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Alternative Population-Adjusted Specifications for Serious-Crime Reporting}}
\label{{tab:population_rate_diagnostics}}
\begin{{threeparttable}}
\begin{{tabular}}{{lccc}}
\toprule
& (1) & (2) & (3) \\
& Unweighted & Population-Weighted & Population-Offset \\
& Rate OLS & Rate WLS & Poisson \\
\midrule
Hispanic $\times$ Post
& {ols_beta:.3f}{stars(ols_p)}
& {wls_beta:.3f}{stars(wls_p)}
& -- \\
& ({ols_se:.3f})
& ({wls_se:.3f})
& \\
\addlinespace
Hispanic $\times$ Post IRR
& -- & -- & {poisson_irr:.3f}{stars(poisson_p)} \\
& & & ({poisson_irr_se:.3f}) \\
\addlinespace
Implied pct. change
& -- & -- & {poisson_pct:.2f} \\
\midrule
Observations
& {int(ols_rate.nobs):,}
& {int(wls_rate.nobs):,}
& {int(poisson_offset.nobs):,} \\
Census-tract clusters
& {df_ppml['tract_geoid'].nunique():,}
& {df_ppml['tract_geoid'].nunique():,}
& {df_ppml['tract_geoid'].nunique():,} \\
Tract $\times$ ethnicity FE
& Yes & Yes & Yes \\
Quarter FE
& Yes & Yes & Yes \\
Population adjustment
& None & Population weights & Exposure offset \\
OLS/WLS $R^2$
& {ols_rate.rsquared:.3f}
& {wls_rate.rsquared:.3f}
& -- \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} All specifications use the same estimation sample. In columns (1) and (2), the dependent variable is the number of serious incidents reported per 100 residents of the corresponding ethnicity in a Census tract and quarter. Column (1) estimates this constructed rate by unweighted OLS. Column (2) weights observations by the corresponding ethnicity-specific population, giving less influence to rates calculated from small population denominators. Column (3) instead retains the number of reported serious incidents as the dependent variable and includes the log of the corresponding ethnicity-specific population as an exposure offset in a Poisson model. The Poisson specification therefore models the rate at which reported incidents arise from the underlying population exposure without first constructing a separate rate observation. Column (3) reports an incidence-rate ratio, $\exp(\hat{{\beta}})$, with its delta-method standard error. Population varies by year using the corresponding ACS 5-year estimate. All specifications include tract-by-ethnicity and quarter fixed effects, and standard errors are clustered by Census tract. Tract-by-ethnicity groups with zero serious incidents in every sample quarter and observations with non-positive population exposure are omitted. Post equals one beginning in 2017Q1. $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print()
print(latex)


print()
print("=" * 80)
print("LATEX FIGURE CODE")
print("=" * 80)

print(
r"""
\begin{figure}[!htbp]
\centering
\includegraphics[width=0.75\textwidth]{figures/robustness/serious_rate_dispersion_by_population.pdf}
\caption{Dispersion in Serious-Crime Reporting Rates by Population Denominator}
\label{fig:rate_dispersion_population}
\begin{minipage}{0.90\textwidth}
\footnotesize
\textit{Notes:} The figure plots the standard deviation of the constructed serious-crime reporting rate within bins of the ethnicity-specific Census-tract population. The reporting rate is the number of serious incidents reported by an ethnicity in a tract and quarter per 100 residents of that ethnicity. Population is measured using the corresponding annual ACS 5-year estimate. The sample is restricted to observations used in the population-offset Poisson specification.
\end{minipage}
\end{figure}
"""
)

print(
r"""
\begin{figure}[!htbp]
\centering
\includegraphics[width=0.75\textwidth]{figures/robustness/serious_rate_population_cutoff_sensitivity.pdf}
\caption{Sensitivity of the Serious-Crime Rate Estimate to Small Population Denominators}
\label{fig:rate_population_cutoffs}
\begin{minipage}{0.90\textwidth}
\footnotesize
\textit{Notes:} The figure reports the coefficient on Hispanic $\times$ Post from regressions of the constructed serious-crime reporting rate on the treatment interaction, tract-by-ethnicity fixed effects, and quarter fixed effects. Successive estimates exclude observations with ethnicity-specific Census-tract populations below the indicated threshold. Vertical bars report 95 percent confidence intervals based on standard errors clustered by Census tract.
\end{minipage}
\end{figure}
"""
)

print()
print("Done.")