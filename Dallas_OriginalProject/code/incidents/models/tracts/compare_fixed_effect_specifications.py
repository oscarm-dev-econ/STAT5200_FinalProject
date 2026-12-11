# Compares DiD estimates under three nested census-tract specifications: no fixed effects, tract effects,
# and tract-by-ethnicity plus quarter effects. Prints side-by-side LaTeX regression tables.

import os
import warnings
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# =============================================================================
# SETTINGS
# =============================================================================

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

outcomes_to_run = ["Serious", "Violent", "Property"]

analysis_start = pd.to_datetime("2015-10-01")
analysis_end_exclusive = pd.to_datetime("2019-01-01")

treatment_start = pd.to_datetime("2017-01-01")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def stars_from_pvalue(pval):
    if pd.isna(pval):
        return ""
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""

def format_coef(model, varname):
    if varname not in model.params.index:
        return "--"

    coef = model.params[varname]
    pval = model.pvalues[varname]
    stars = stars_from_pvalue(pval)

    return f"{coef:.3f}{stars}"

def format_se(model, varname):
    if varname not in model.bse.index:
        return ""

    se = model.bse[varname]

    return f"({se:.3f})"

def format_n(model):
    return f"{int(model.nobs):,}"

def format_adj_r2(model):
    return f"{model.rsquared_adj:.3f}"

def estimate_model(df, formula):
    model = smf.ols(formula=formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["tract_geoid"]}
    )

    return model

def approx_pct(model, varname):
    if varname not in model.params.index:
        return "--"

    return f"{100 * (np.exp(model.params[varname]) - 1):.2f}"

def make_latex_table(outcome, models, cluster_count):
    m1 = models["No FE"]
    m2 = models["Tract FE"]
    m3 = models["Full FE"]

    outcome_label = outcome.replace("-", " ").title()
    outcome_label_lower = outcome_label.lower()
    label_outcome = outcome.lower().replace("-", "_").replace(" ", "_")

    latex = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Specification Progression: {outcome_label} Reports}}
\label{{tab:spec_progression_{label_outcome}}}
\begin{{threeparttable}}
\begin{{tabular}}{{lccc}}
\toprule
 & (1) & (2) & (3) \\
 & No FE & Tract FE Only & Full FE \\
\midrule
$Hispanic \times TrumpEra$
 & {format_coef(m1, "did")} & {format_coef(m2, "did")} & {format_coef(m3, "did")} \\
 & {format_se(m1, "did")} & {format_se(m2, "did")} & {format_se(m3, "did")} \\
\addlinespace
$Hispanic$
 & {format_coef(m1, "hispanic")} & {format_coef(m2, "hispanic")} & -- \\
 & {format_se(m1, "hispanic")} & {format_se(m2, "hispanic")} &  \\
\addlinespace
$TrumpEra$
 & {format_coef(m1, "trump_era")} & {format_coef(m2, "trump_era")} & -- \\
 & {format_se(m1, "trump_era")} & {format_se(m2, "trump_era")} &  \\
\addlinespace
Approx. pct. change from interaction
 & {approx_pct(m1, "did")} & {approx_pct(m2, "did")} & {approx_pct(m3, "did")} \\
\midrule
Observations
 & {format_n(m1)} & {format_n(m2)} & {format_n(m3)} \\
Adjusted $R^2$
 & {format_adj_r2(m1)} & {format_adj_r2(m2)} & {format_adj_r2(m3)} \\
Clusters
 & {cluster_count:,} & {cluster_count:,} & {cluster_count:,} \\
\midrule
Tract FE
 & No & Yes & No \\
Tract-by-ethnicity FE
 & No & No & Yes \\
Quarter FE
 & No & No & Yes \\
Clustered SEs
 & Tract & Tract & Tract \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}
\footnotesize
\item Notes: The dependent variable is $\log(1+\text{{Incidents}}_{{gct}})$ for {outcome_label_lower} reports, where $g$ indexes complainant ethnicity, $c$ indexes census tract, and $t$ indexes quarter. $Hispanic$ equals one for Hispanic complainant ethnicity. $TrumpEra$ equals one beginning in 2017Q1. Column (1) includes no fixed effects. Column (2) adds census tract fixed effects only. Column (3) is the full baseline difference-in-differences specification with tract-by-ethnicity fixed effects and quarter fixed effects. In Column (3), the main effects for $Hispanic$ and $TrumpEra$ are absorbed by the fixed effects and are therefore not separately estimated. Standard errors are clustered by census tract. Approximate percent change is calculated as $100[\exp(\hat{{\beta}})-1]$. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

    return latex.strip()

# =============================================================================
# READ DATA
# =============================================================================

panel = pd.read_csv(panel_file, low_memory=False)

panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["tract_geoid"] = panel["tract_geoid"].astype(str)
panel["eth_group"] = panel["eth_group"].astype(str)
panel["outcome_group"] = panel["outcome_group"].astype(str)
panel["quarter"] = panel["quarter"].astype(str)

panel = panel[
    panel["quarter_date"].notna()
    & (panel["quarter_date"] >= analysis_start)
    & (panel["quarter_date"] < analysis_end_exclusive)
].copy()

panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["trump_era"] = np.where(panel["quarter_date"] >= treatment_start, 1, 0)
panel["did"] = panel["hispanic"] * panel["trump_era"]

panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

# =============================================================================
# RUN MODELS AND PRINT ONLY LATEX TABLES
# =============================================================================

latex_tables = []

for outcome in outcomes_to_run:
    df = panel[panel["outcome_group"] == outcome].copy()

    df = df[
        df["log_incident_count"].notna()
        & df["hispanic"].notna()
        & df["trump_era"].notna()
        & df["did"].notna()
        & df["tract_geoid"].notna()
        & df["tract_eth_fe"].notna()
        & df["quarter"].notna()
    ].copy()

    cluster_count = df["tract_geoid"].nunique()

    models = {
        "No FE": estimate_model(
            df,
            "log_incident_count ~ hispanic + trump_era + did"
        ),
        "Tract FE": estimate_model(
            df,
            "log_incident_count ~ hispanic + trump_era + did + C(tract_geoid)"
        ),
        "Full FE": estimate_model(
            df,
            "log_incident_count ~ did + C(tract_eth_fe) + C(quarter)"
        )
    }

    latex_tables.append(make_latex_table(outcome, models, cluster_count))

print("\n\n".join(latex_tables))