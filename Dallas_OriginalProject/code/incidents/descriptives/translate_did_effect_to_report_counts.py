# Uses an assumed DiD coefficient and observed pre-policy serious-crime counts to quantify the implied change.
# Translates a log-point estimate into percentage changes and approximate numbers of reports per tract and year.

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls")
PANEL_FILE = ROOT / "data" / "dallas_police_incidents_tract_quarter_panel.csv"

BETA = -0.034

PRE_START = "2015Q4"
PRE_END = "2016Q4"

POST_START = "2017Q1"
POST_END = "2018Q4"


df = pd.read_csv(PANEL_FILE)

print("Columns:")
print(df.columns.tolist())

df["quarter_period"] = pd.PeriodIndex(
    df["quarter"].astype(str),
    freq="Q"
)

pre_start = pd.Period(PRE_START, freq="Q")
pre_end = pd.Period(PRE_END, freq="Q")

post_start = pd.Period(POST_START, freq="Q")
post_end = pd.Period(POST_END, freq="Q")


# Keep Hispanic serious-report cells
serious_hisp = df[
    (df["eth_group"] == "Hispanic")
    & (df["outcome_group"] == "Serious")
].copy()


# Pre-treatment sample
pre = serious_hisp[
    (serious_hisp["quarter_period"] >= pre_start)
    & (serious_hisp["quarter_period"] <= pre_end)
].copy()


# Post-treatment sample
post = serious_hisp[
    (serious_hisp["quarter_period"] >= post_start)
    & (serious_hisp["quarter_period"] <= post_end)
].copy()


# ------------------------------------------------------------
# Basic checks
# ------------------------------------------------------------

n_tracts = serious_hisp["tract_geoid"].nunique()
n_pre_quarters = pre["quarter_period"].nunique()
n_post_quarters = post["quarter_period"].nunique()

print("\n" + "=" * 70)
print("SAMPLE CHECKS")
print("=" * 70)

print(f"Number of census tracts:       {n_tracts}")
print(f"Number of pre quarters:        {n_pre_quarters}")
print(f"Number of post quarters:       {n_post_quarters}")

print("\nPre quarters:")
print(sorted(pre["quarter"].unique()))

print("\nPost quarters:")
print(sorted(post["quarter"].unique()))


# ------------------------------------------------------------
# Jacome-style baseline:
# average Hispanic serious reports per tract per quarter
# ------------------------------------------------------------

mean_pre_tract_quarter = pre["incident_count"].mean()

print("\n" + "=" * 70)
print("PRE-POLICY BASELINE")
print("=" * 70)

print(
    f"Mean Hispanic serious reports per tract-quarter: "
    f"{mean_pre_tract_quarter:.3f}"
)


# ------------------------------------------------------------
# Convert log coefficient into exact percentage change
# ------------------------------------------------------------

pct_change = np.exp(BETA) - 1

decline_fraction = 1 - np.exp(BETA)

print("\n" + "=" * 70)
print("ESTIMATED EFFECT")
print("=" * 70)

print(f"Regression coefficient:                 {BETA:.3f}")
print(f"Exact percentage change:                {pct_change * 100:.2f}%")
print(f"Absolute decline fraction:              {decline_fraction:.5f}")


# ------------------------------------------------------------
# Implied fewer reports per tract-quarter
# ------------------------------------------------------------

fewer_per_tract_quarter = (
    mean_pre_tract_quarter * decline_fraction
)

print(
    f"Fewer serious reports per tract-quarter: "
    f"{fewer_per_tract_quarter:.3f}"
)


# ------------------------------------------------------------
# Jacome-style citywide total over post-treatment period
# ------------------------------------------------------------

total_fewer_reports = (
    fewer_per_tract_quarter
    * n_tracts
    * n_post_quarters
)

print("\n" + "=" * 70)
print("JACOME-STYLE CITYWIDE MAGNITUDE")
print("=" * 70)

print(
    f"Fewer reports per tract-quarter:   "
    f"{fewer_per_tract_quarter:.3f}"
)

print(
    f"Number of census tracts:           "
    f"{n_tracts}"
)

print(
    f"Number of post-treatment quarters: "
    f"{n_post_quarters}"
)

print(
    f"Implied fewer Hispanic serious reports, "
    f"2017Q1-2018Q4: {total_fewer_reports:,.1f}"
)


# ------------------------------------------------------------
# Equivalent annual number
# ------------------------------------------------------------

annual_fewer_reports = (
    fewer_per_tract_quarter
    * n_tracts
    * 4
)

print(
    f"Implied fewer reports per year:    "
    f"{annual_fewer_reports:,.1f}"
)


# ------------------------------------------------------------
# Cross-check using citywide pre-period quarterly counts
# ------------------------------------------------------------

quarterly_pre_totals = (
    pre.groupby("quarter_period")["incident_count"]
    .sum()
)

mean_citywide_pre_quarter = quarterly_pre_totals.mean()

crosscheck_total = (
    mean_citywide_pre_quarter
    * decline_fraction
    * n_post_quarters
)

print("\n" + "=" * 70)
print("CROSS-CHECK")
print("=" * 70)

print(
    f"Mean citywide Hispanic serious reports/quarter: "
    f"{mean_citywide_pre_quarter:,.1f}"
)

print(
    f"Cross-check total fewer reports: "
    f"{crosscheck_total:,.1f}"
)


# ------------------------------------------------------------
# Paper-ready wording
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PAPER-READY INTERPRETATION")
print("=" * 70)

print(
    f"The estimated {decline_fraction * 100:.1f} percent decline in "
    f"Hispanic-reported serious incidents implies approximately "
    f"{fewer_per_tract_quarter:.2f} fewer serious reports per census "
    f"tract per quarter. Across {n_tracts} census tracts and the "
    f"{n_post_quarters} post-treatment quarters from 2017Q1 through "
    f"2018Q4, this corresponds to approximately "
    f"{total_fewer_reports:,.0f} fewer serious incidents reported by "
    f"Hispanic complainants."
)