# Estimates event-study regressions by census tract and offense category around 2017Q1.
# Uses tract-by-ethnicity and quarter fixed effects, tests joint pre-trends, and saves coefficient plots.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
figures_folder = os.path.join(spt_root, "figures", "event_study")

panel_file = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")

os.makedirs(figures_folder, exist_ok=True)

outcomes_to_run = ["Serious", "Violent", "Property", "Low-level", "Non-criminal", "All"]

policy_quarter = pd.Period("2017Q1", freq="Q")
reference_relative_quarter = -1

min_relative_quarter = None
max_relative_quarter = None

print("Reading tract-quarter panel...")
panel = pd.read_csv(panel_file, low_memory=False)

panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["quarter_period"] = panel["quarter_date"].dt.to_period("Q")
panel["relative_quarter"] = panel["quarter_period"].apply(lambda q: q.ordinal - policy_quarter.ordinal)

panel["tract_geoid"] = panel["tract_geoid"].astype(str)
panel["eth_group"] = panel["eth_group"].astype(str)
panel["quarter"] = panel["quarter"].astype(str)
panel["outcome_group"] = panel["outcome_group"].astype(str)

panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["tract_eth_fe"] = panel["tract_geoid"] + "_" + panel["eth_group"]

print("Rows:", len(panel))
print("Tracts:", panel["tract_geoid"].nunique())
print("Outcomes:", sorted(panel["outcome_group"].dropna().unique().tolist()))
print()

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 22,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 1.2,
    "axes.edgecolor": "0.15",
    "xtick.color": "0.15",
    "ytick.color": "0.15",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

coef_color = "#2F5D7C"
ci_color = "#2F5D7C"
policy_color = "0.25"
zero_color = "0.25"
grid_color = "0.86"

all_event_rows = []
pretrend_rows = []

for outcome in outcomes_to_run:
    print("=" * 80)
    print("Running census-tract event study for:", outcome)

    df = panel[panel["outcome_group"] == outcome].copy()

    df = df[
        df["log_incident_count"].notna()
        & df["relative_quarter"].notna()
        & df["tract_eth_fe"].notna()
        & df["quarter"].notna()
        & df["tract_geoid"].notna()
    ].copy()

    if min_relative_quarter is not None:
        df = df[df["relative_quarter"] >= min_relative_quarter].copy()

    if max_relative_quarter is not None:
        df = df[df["relative_quarter"] <= max_relative_quarter].copy()

    relative_quarters = sorted(df["relative_quarter"].unique().tolist())

    if reference_relative_quarter not in relative_quarters:
        raise ValueError(
            f"For outcome {outcome}, omitted reference quarter {reference_relative_quarter} "
            f"(2016Q4) is not present in the data."
        )

    event_terms = []

    for rq in relative_quarters:
        if rq == reference_relative_quarter:
            continue

        col = f"event_m{abs(int(rq))}" if rq < 0 else f"event_p{int(rq)}"
        df[col] = np.where((df["hispanic"] == 1) & (df["relative_quarter"] == rq), 1, 0)
        event_terms.append(col)

    formula = "log_incident_count ~ " + " + ".join(event_terms) + " + C(tract_eth_fe) + C(quarter)"

    model = smf.ols(formula=formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["tract_geoid"]}
    )

    event_rows = []

    for rq in relative_quarters:
        if rq == reference_relative_quarter:
            coef = 0.0
            se = np.nan
            pval = np.nan
            ci_low = np.nan
            ci_high = np.nan
            term = "omitted_reference"
        else:
            term = f"event_m{abs(int(rq))}" if rq < 0 else f"event_p{int(rq)}"
            coef = model.params[term]
            se = model.bse[term]
            pval = model.pvalues[term]
            ci_low = coef - 1.96 * se
            ci_high = coef + 1.96 * se

        quarter_label = str(policy_quarter + int(rq))

        row = {
            "outcome": outcome,
            "relative_quarter": int(rq),
            "quarter_label": quarter_label,
            "coef": coef,
            "se": se,
            "p_value": pval,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n": int(model.nobs),
            "clusters": df["tract_geoid"].nunique(),
            "r_squared": model.rsquared
        }

        event_rows.append(row)
        all_event_rows.append(row)

    pre_terms = []

    for rq in relative_quarters:
        if rq < 0 and rq != reference_relative_quarter:
            pre_terms.append(f"event_m{abs(int(rq))}")

    if len(pre_terms) > 0:
        hypothesis = " = 0, ".join(pre_terms) + " = 0"
        pretest = model.f_test(hypothesis)

        pretrend_rows.append({
            "outcome": outcome,
            "f_stat": float(pretest.fvalue),
            "p_value": float(pretest.pvalue),
            "n": int(model.nobs),
            "clusters": df["tract_geoid"].nunique()
        })

        print("Pretrend F-stat:", float(pretest.fvalue))
        print("Pretrend p-value:", float(pretest.pvalue))

    plot_df = pd.DataFrame(event_rows).sort_values("relative_quarter").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 8))

    plot_df_nonref = plot_df[plot_df["relative_quarter"] != reference_relative_quarter].copy()

    ax.errorbar(
        plot_df_nonref["relative_quarter"],
        plot_df_nonref["coef"],
        yerr=1.96 * plot_df_nonref["se"],
        fmt="none",
        ecolor=ci_color,
        elinewidth=2.4,
        capsize=6,
        capthick=2.0,
        alpha=0.65,
        zorder=1
    )

    ax.plot(
        plot_df["relative_quarter"],
        plot_df["coef"],
        color=coef_color,
        marker="o",
        linewidth=3.0,
        markersize=10,
        markerfacecolor=coef_color,
        markeredgecolor=coef_color,
        zorder=2
    )

    ax.axhline(0, color=zero_color, linewidth=1.8)
    ax.axvline(-0.5, color=policy_color, linestyle=":", linewidth=2.6)

    y_top = ax.get_ylim()[1]
    y_bottom = ax.get_ylim()[0]
    y_pos = y_top - 0.02 * (y_top - y_bottom)

    ax.text(
        -0.45,
        y_pos,
        "Trump / SC\n2017Q1",
        ha="left",
        va="top",
        fontsize=16,
        color=policy_color
    )

    ax.set_title(f"Event Study: {outcome} Reports", pad=18)
    ax.set_xlabel("Quarters relative to 2017Q1", labelpad=10)
    ax.set_ylabel("Hispanic relative to non-Hispanic", labelpad=10)

    ax.grid(axis="y", color=grid_color, linewidth=1.2)
    ax.grid(axis="x", visible=False)

    ax.set_xticks([rq for rq in relative_quarters if rq % 2 == 0])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.15")
    ax.spines["bottom"].set_color("0.15")
    ax.spines["left"].set_linewidth(1.6)
    ax.spines["bottom"].set_linewidth(1.6)

    ax.tick_params(axis="both", length=4.0, width=1.0, color="0.15")

    note_text = (
        "Notes: Omitted quarter is 2016Q4. Bars show 95% confidence intervals. "
        "Standard errors clustered by census tract."
    )

    fig.text(0.02, 0.02, note_text, ha="left", va="bottom", fontsize=12, color="0.20")

    plt.tight_layout(rect=[0, 0.07, 1, 1])

    safe_outcome = outcome.lower().replace("-", "_").replace(" ", "_")
    png_file = os.path.join(figures_folder, f"event_study_tract_{safe_outcome}.png")
    pdf_file = os.path.join(figures_folder, f"event_study_tract_{safe_outcome}.pdf")

    fig.savefig(png_file, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_file, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", png_file)
    print("Saved:", pdf_file)
    print()

event_results = pd.DataFrame(all_event_rows)
pretrend_results = pd.DataFrame(pretrend_rows)

print("=" * 80)
print("PRETREND TESTS")
print("=" * 80)

if len(pretrend_results) > 0:
    print(pretrend_results.to_string(index=False))
else:
    print("No pretrend tests available.")

print()
print("=" * 80)
print("Done.")
print("Figures saved in:")
print(figures_folder)