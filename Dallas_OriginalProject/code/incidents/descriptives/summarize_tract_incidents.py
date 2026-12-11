# Summarizes the census-tract incident sample by complainant ethnicity and offense category.
# Reports sample composition and geographic coverage and prints a LaTeX descriptive-statistics table.

import pandas as pd
import numpy as np
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

incident_file = os.path.join(data_folder, "dallas_police_incidents_incident_level_tract.csv")
panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

inc = pd.read_csv(incident_file, low_memory=False)
panel = pd.read_csv(panel_file, low_memory=False)

inc["reporteddate"] = pd.to_datetime(inc["reporteddate"], errors="coerce")
inc["eth_group"] = inc["eth_group"].astype(str)
inc["offense_group"] = inc["offense_group"].astype(str)
inc["tract_geoid"] = inc["tract_geoid"].astype(str)

panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["eth_group"] = panel["eth_group"].astype(str)
panel["outcome_group"] = panel["outcome_group"].astype(str)
panel["tract_geoid"] = panel["tract_geoid"].astype(str)

inc = inc[inc["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()
panel = panel[panel["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()

all_inc = inc.copy()
hisp_inc = inc[inc["eth_group"] == "Hispanic"].copy()
nonhisp_inc = inc[inc["eth_group"] == "Non-Hispanic"].copy()

def share_or_missing(numerator, denominator):
    if denominator == 0:
        return "."
    return f"{numerator / denominator:.2f}"

def count_or_missing(x):
    return f"{int(x):,}"

def offense_share(df, offense):
    if len(df) == 0:
        return "."

    if offense == "Serious":
        val = df["offense_group"].isin(["Violent", "Property"]).mean()
    else:
        val = (df["offense_group"] == offense).mean()

    return f"{val:.2f}"

summary_rows = []

summary_rows.append([
    "Hispanic complainant",
    share_or_missing(len(hisp_inc), len(all_inc)),
    ".",
    "."
])

summary_rows.append([
    "Non-Hispanic complainant",
    share_or_missing(len(nonhisp_inc), len(all_inc)),
    ".",
    "."
])

summary_rows.append([
    "Serious crime",
    offense_share(all_inc, "Serious"),
    offense_share(hisp_inc, "Serious"),
    offense_share(nonhisp_inc, "Serious")
])

summary_rows.append([
    "Violent crime",
    offense_share(all_inc, "Violent"),
    offense_share(hisp_inc, "Violent"),
    offense_share(nonhisp_inc, "Violent")
])

summary_rows.append([
    "Property crime",
    offense_share(all_inc, "Property"),
    offense_share(hisp_inc, "Property"),
    offense_share(nonhisp_inc, "Property")
])

summary_rows.append([
    "Low-level offense",
    offense_share(all_inc, "Low-level"),
    offense_share(hisp_inc, "Low-level"),
    offense_share(nonhisp_inc, "Low-level")
])

summary_rows.append([
    "Non-criminal incident",
    offense_share(all_inc, "Non-criminal"),
    offense_share(hisp_inc, "Non-criminal"),
    offense_share(nonhisp_inc, "Non-criminal")
])

summary_rows.append([
    "Observations",
    count_or_missing(len(all_inc)),
    count_or_missing(len(hisp_inc)),
    count_or_missing(len(nonhisp_inc))
])

summary_rows.append([
    "Census tracts",
    count_or_missing(all_inc["tract_geoid"].nunique()),
    count_or_missing(hisp_inc["tract_geoid"].nunique()),
    count_or_missing(nonhisp_inc["tract_geoid"].nunique())
])

latex_rows = []

for row in summary_rows:
    latex_rows.append(f"{row[0]} & {row[1]} & {row[2]} & {row[3]} \\\\")

latex_table = r"""
\begin{table}[!htbp]
\centering
\caption{Summary Statistics for Police Incidents in Dallas, by Ethnicity of Complainant}
\label{tab:summary_stats_tract}
\begin{threeparttable}
\begin{tabular}{lccc}
\toprule
 & All Incidents & Hispanic Complainant & Non-Hispanic Complainant \\
\midrule
""" + "\n".join(latex_rows) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item Notes: This table uses the census-tract incident-level analysis file. The sample includes incidents from 2015Q3 through 2019Q4 with usable reported dates, census tract assignment, and Hispanic or non-Hispanic complainant ethnicity. Each incident number is counted once. Serious crime refers to violent or property incidents. Shares are calculated within each column.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""

print(latex_table)