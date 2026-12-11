# Estimates quarterly event-study effects on Hispanic relative to non-Hispanic police reports by beat.
# Uses 2016Q4 as the reference quarter, tests pre-treatment coefficients, and plots 95% confidence intervals.

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")
figures_folder = os.path.join(spt_root, "figures", "event_study")

panel_file = os.path.join(data_folder, "dallas_police_incidents_beat_quarter_panel.csv")
results_file = os.path.join(output_folder, "event_study_results.csv")
pretrend_file = os.path.join(output_folder, "event_study_pretrend_tests.csv")

os.makedirs(output_folder, exist_ok=True)
os.makedirs(figures_folder, exist_ok=True)

policy_quarter = pd.Period("2017Q1", freq="Q")
reference_relative_quarter = -1

outcomes = ["Serious", "Violent", "Property", "Low-level", "Non-criminal", "All"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white"
})

panel = pd.read_csv(panel_file, low_memory=False)
panel["quarter_date"] = pd.to_datetime(panel["quarter_date"], errors="coerce")
panel["quarter_period"] = panel["quarter_date"].dt.to_period("Q")
panel["relative_quarter"] = panel["quarter_period"].apply(lambda x: x.ordinal - policy_quarter.ordinal)

panel["beat"] = panel["beat"].astype(str)
panel["quarter"] = panel["quarter"].astype(str)
panel["eth_group"] = panel["eth_group"].astype(str)
panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["beat_eth_fe"] = panel["beat"] + "_" + panel["eth_group"]

all_results = []
pretrend_results = []

def event_var_name(k):
    if k < 0:
        return "event_m" + str(abs(k))
    if k > 0:
        return "event_p" + str(k)
    return "event_0"

def clean_file_name(x):
    return x.lower().replace(" ", "_").replace("-", "_")

def make_event_plot(results_df, outcome):
    temp = results_df[results_df["outcome"] == outcome].copy()
    temp = temp.sort_values("relative_quarter")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    ax.axhline(0, color="0.25", linewidth=0.9)
    ax.axvline(-0.5, color="0.25", linestyle=(0, (1, 2)), linewidth=1.2)

    ax.errorbar(
        temp["relative_quarter"],
        temp["coef"],
        yerr=1.96 * temp["se"],
        fmt="o-",
        color="black",
        ecolor="0.35",
        elinewidth=1.1,
        capsize=3,
        markersize=4.5,
        linewidth=1.5
    )

    ax.text(-0.45, ax.get_ylim()[1], "Trump / SC\n2017Q1", ha="left", va="top", fontsize=9, color="0.25")

    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.grid(axis="x", visible=False)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.spines["left"].set_color("0.3")
    ax.spines["bottom"].set_color("0.3")
    ax.tick_params(axis="both", colors="0.2", length=3)

    ax.set_title("Event Study: " + outcome + " Reports", pad=12)
    ax.set_xlabel("Quarters relative to 2017Q1")
    ax.set_ylabel("Hispanic relative to non-Hispanic")
    ax.xaxis.set_major_locator(mtick.MaxNLocator(integer=True))

    note = "Omitted quarter is 2016Q4. Bars show 95% confidence intervals. Standard errors clustered by beat."
    fig.text(0.01, 0.015, "Notes: " + note, ha="left", va="bottom", fontsize=8.5, color="0.25")

    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.13, right=0.98)

    png_file = os.path.join(figures_folder, "event_study_" + clean_file_name(outcome) + ".png")
    pdf_file = os.path.join(figures_folder, "event_study_" + clean_file_name(outcome) + ".pdf")

    fig.savefig(png_file, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_file, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", png_file)
    print("Saved:", pdf_file)

for outcome in outcomes:
    print()
    print("Running event study for:", outcome)

    df = panel[panel["outcome_group"] == outcome].copy()
    rel_quarters = sorted(df["relative_quarter"].dropna().unique().astype(int).tolist())
    event_quarters = [k for k in rel_quarters if k != reference_relative_quarter]

    event_cols = []

    for k in event_quarters:
        col = event_var_name(k)
        df[col] = np.where((df["relative_quarter"] == k) & (df["hispanic"] == 1), 1, 0)
        event_cols.append(col)

    formula = "log_incident_count ~ " + " + ".join(event_cols) + " + C(beat_eth_fe) + C(quarter)"
    model = smf.ols(formula=formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["beat"]})

    for k in rel_quarters:
        col = event_var_name(k)

        if k == reference_relative_quarter:
            coef = 0.0
            se = np.nan
            t_stat = np.nan
            p_value = np.nan
            ci_low = np.nan
            ci_high = np.nan
            stars = ""
        else:
            coef = model.params[col]
            se = model.bse[col]
            t_stat = model.tvalues[col]
            p_value = model.pvalues[col]
            ci_low = coef - 1.96 * se
            ci_high = coef + 1.96 * se

            if p_value < 0.01:
                stars = "***"
            elif p_value < 0.05:
                stars = "**"
            elif p_value < 0.10:
                stars = "*"
            else:
                stars = ""

        all_results.append({
            "outcome": outcome,
            "relative_quarter": k,
            "quarter": str((policy_quarter + k)),
            "coef": coef,
            "se": se,
            "stars": stars,
            "t_stat": t_stat,
            "p_value": p_value,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n": int(model.nobs),
            "clusters": df["beat"].nunique(),
            "r_squared": model.rsquared,
            "reference_quarter": "2016Q4"
        })

    pre_cols = [event_var_name(k) for k in event_quarters if k <= -2]

    if len(pre_cols) > 0:
        restriction = " = ".join(pre_cols) + " = 0"
        pretest = model.f_test(restriction)
        pretrend_p = float(pretest.pvalue)
        pretrend_f = float(pretest.fvalue)
        pretrend_df_num = float(pretest.df_num)
        pretrend_df_denom = float(pretest.df_denom)
    else:
        pretrend_p = np.nan
        pretrend_f = np.nan
        pretrend_df_num = np.nan
        pretrend_df_denom = np.nan

    pretrend_results.append({
        "outcome": outcome,
        "pretrend_test": "All pre-treatment event-study coefficients before 2016Q4 equal zero",
        "f_stat": pretrend_f,
        "p_value": pretrend_p,
        "df_num": pretrend_df_num,
        "df_denom": pretrend_df_denom,
        "n": int(model.nobs),
        "clusters": df["beat"].nunique()
    })

results_df = pd.DataFrame(all_results)
pretrend_df = pd.DataFrame(pretrend_results)

results_df.to_csv(results_file, index=False)
pretrend_df.to_csv(pretrend_file, index=False)

print()
print("Saved event-study results:")
print(results_file)

print()
print("Saved pretrend tests:")
print(pretrend_file)

for outcome in outcomes:
    make_event_plot(results_df, outcome)

print()
print("Pretrend tests:")
print(pretrend_df[["outcome", "f_stat", "p_value", "n", "clusters"]])

print()
print("Done.")
print("Figures saved in:")
print(figures_folder)