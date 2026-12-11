# Matches arrest records to Hispanic- and non-Hispanic-reported incidents and checks duplicate arrest IDs.
# Compares quarterly Hispanic-arrestee shares for the two complainant groups and plots their trends.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"

incident_file = os.path.join(root, "data", "dallas_police_incidents_incident_level_tract.csv")
arrest_file = os.path.join(root, "data", "dallas_police_arrests_raw.csv")
figure_folder = os.path.join(root, "figures", "arrests")

os.makedirs(figure_folder, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"
plt.rcParams["xtick.major.width"] = 0.9
plt.rcParams["ytick.major.width"] = 0.9
plt.rcParams["xtick.major.size"] = 5
plt.rcParams["ytick.major.size"] = 5
plt.rcParams["legend.frameon"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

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

def share_tick_formatter(y, pos):
    if abs(y) < 1e-9:
        return "0"

    s = f"{y:.1f}"

    if s.startswith("0"):
        return s[1:]

    if s.startswith("-0"):
        return "-" + s[2:]

    return s

def style_axis(ax):
    ax.tick_params(axis="both", labelsize=11)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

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
    raise ValueError("Incident-level file does not cover the full requested 2015Q4-2018Q4 period.")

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
duplicate_number_rows = arrests[has_number & arrests["arrestnumber"].duplicated(keep=False)].copy()

print("Rows belonging to duplicated arrestnumbers:", f"{len(duplicate_number_rows):,}")
print("Unique duplicated arrestnumbers:", f"{duplicate_number_rows['arrestnumber'].nunique():,}")

if len(duplicate_number_rows) > 0:
    duplicate_check = duplicate_number_rows.groupby("arrestnumber").agg(incidentnums=("incidentnum", "nunique"), arrest_dates=("ararrestdate", "nunique"), races=("race", "nunique"), ethnics=("ethnic", "nunique"))
    conflicting_duplicates = duplicate_check[(duplicate_check["incidentnums"] > 1) | (duplicate_check["arrest_dates"] > 1) | (duplicate_check["races"] > 1) | (duplicate_check["ethnics"] > 1)]

    print("Duplicated arrestnumbers with conflicting information:", f"{len(conflicting_duplicates):,}")

    if len(conflicting_duplicates) > 0:
        print()
        print("First conflicting arrestnumbers:")
        print(conflicting_duplicates.head(30).to_string())
        raise ValueError("Duplicate arrestnumbers contain conflicting incidentnum, date, race, or ethnic values.")

    print("All duplicate arrestnumbers are internally consistent.")

arrests_with_number = arrests[has_number].drop_duplicates(subset=["arrestnumber"]).copy()

arrests_without_number = arrests[~has_number].copy()
missing_number_exact_duplicates = arrests_without_number.duplicated().sum()

print("Exact duplicate rows among arrests with missing arrestnumber:", f"{missing_number_exact_duplicates:,}")

arrests_without_number = arrests_without_number.drop_duplicates().copy()
arrests = pd.concat([arrests_with_number, arrests_without_number], ignore_index=True)

print("Arrest records after duplicate handling:", f"{len(arrests):,}")


print()
print("STEP 4: Restrict arrests to 2015Q4-2018Q4")

arrests = arrests[arrests["ararrestdate"].notna()].copy()
arrests["quarter"] = arrests["ararrestdate"].dt.to_period("Q")
arrests = arrests[(arrests["quarter"] >= start_q) & (arrests["quarter"] <= end_q)].copy()

print("Arrest records in analysis window:", f"{len(arrests):,}")
print("Unique arrestnumbers in window:", f"{arrests.loc[arrests['arrestnumber'] != '[MISSING]', 'arrestnumber'].nunique():,}")
print("Unique incidentnums in window:", f"{arrests['incidentnum'].nunique():,}")


print()
print("STEP 5: Inspect race and ethnic coding")

override_rows = arrests[(arrests["ethnic"] == "Hispanic or Latino") & (arrests["race"] != "Hispanic or Latino")].copy()

print("Rows where ethnic = Hispanic or Latino but race says something else:", f"{len(override_rows):,}")

if len(override_rows) > 0:
    override_table = override_rows.groupby(["race", "ethnic"]).size().reset_index(name="count").sort_values("count", ascending=False)
    print()
    print(override_table.to_string(index=False))

print()
print("Weird race values:")

weird = ["NH", "[MISSING]", "Unknown", "H", "Non-Hispanic or Latino"]
weird_tab = arrests[arrests["race"].isin(weird)].groupby(["race", "ethnic"]).size().reset_index(name="count")

if len(weird_tab) > 0:
    print(weird_tab.sort_values(["race", "count"], ascending=[True, False]).to_string(index=False))
else:
    print("None found.")


print()
print("STEP 6: Classify arrestee ethnicity")

arrests["arrestee_eth_group"] = arrests.apply(lambda r: classify_arrestee(r["race"], r["ethnic"]), axis=1)

print(arrests["arrestee_eth_group"].value_counts(dropna=False).to_string())


print()
print("STEP 7: Match arrests to reporter ethnicity")

matched = arrests.merge(reporter_lookup, on="incidentnum", how="inner", validate="many_to_one")

print("Matched arrestees:", f"{len(matched):,}")
print("Unique matched incidentnums:", f"{matched['incidentnum'].nunique():,}")

print()
print("Matched arrestees by reporter ethnicity:")
print(matched["reporter_eth_group"].value_counts().to_string())

for reporter in ["Hispanic", "Non-Hispanic"]:
    temp = matched[matched["reporter_eth_group"] == reporter]
    arrests_per_incident = temp.groupby("incidentnum").size()

    print()
    print(reporter, "reporters:")
    print("Arrestees:", f"{len(temp):,}")
    print("Unique incidentnums:", f"{temp['incidentnum'].nunique():,}")
    print("Incidents with more than one arrestee:", f"{(arrests_per_incident > 1).sum():,}")
    print("Maximum arrestees attached to one incident:", f"{arrests_per_incident.max():,}" if len(arrests_per_incident) > 0 else "0")


print()
print("STEP 8: Calculate quarterly Hispanic-arrestee shares")

quarter_index = pd.period_range(start_q, end_q, freq="Q")
summary_rows = []

for reporter in ["Hispanic", "Non-Hispanic"]:
    temp = matched[matched["reporter_eth_group"] == reporter].copy()
    tab = temp.groupby(["quarter", "arrestee_eth_group"]).size().unstack(fill_value=0).reindex(quarter_index, fill_value=0)

    for c in ["Hispanic", "Non-Hispanic", "Unknown"]:
        if c not in tab.columns:
            tab[c] = 0

    tab["classified_total"] = tab["Hispanic"] + tab["Non-Hispanic"]
    tab["all_total"] = tab["classified_total"] + tab["Unknown"]
    tab["share_hispanic"] = np.where(tab["classified_total"] > 0, tab["Hispanic"] / tab["classified_total"], np.nan)
    tab["share_unknown"] = np.where(tab["all_total"] > 0, tab["Unknown"] / tab["all_total"], np.nan)

    tab = tab.reset_index().rename(columns={"index": "quarter"})
    tab["reporter_eth_group"] = reporter
    summary_rows.append(tab)

plot_df = pd.concat(summary_rows, ignore_index=True)
plot_df["quarter_label"] = plot_df["quarter"].astype(str).str.lower()

print()
print(plot_df[["quarter", "reporter_eth_group", "Hispanic", "Non-Hispanic", "Unknown", "classified_total", "share_hispanic", "share_unknown"]].to_string(index=False))


print()
print("STEP 9: Pooled pre/post shares")

plot_df["post"] = plot_df["quarter"] >= treat_q

for reporter in ["Hispanic", "Non-Hispanic"]:
    reporter_arrests = matched[matched["reporter_eth_group"] == reporter].copy()
    reporter_arrests["post"] = reporter_arrests["quarter"] >= treat_q

    print()
    print(reporter, "reporters:")

    shares = {}

    for post_value, period_name in [(False, "Pre"), (True, "Post")]:
        temp = reporter_arrests[reporter_arrests["post"] == post_value]
        h = int((temp["arrestee_eth_group"] == "Hispanic").sum())
        nh = int((temp["arrestee_eth_group"] == "Non-Hispanic").sum())
        u = int((temp["arrestee_eth_group"] == "Unknown").sum())
        share = h / (h + nh) if h + nh > 0 else np.nan
        shares[period_name] = share

        print(period_name, "Hispanic arrestees:", f"{h:,}")
        print(period_name, "Non-Hispanic arrestees:", f"{nh:,}")
        print(period_name, "Unknown arrestees:", f"{u:,}")
        print(period_name, "Hispanic share:", f"{100 * share:.2f}%")

    print("Post minus pre:", f"{100 * (shares['Post'] - shares['Pre']):.2f} percentage points")


print()
print("STEP 10: Create comparison figure")

quarters = list(quarter_index)
x_lookup = {q: i for i, q in enumerate(quarters)}

plot_df["x"] = plot_df["quarter"].map(x_lookup)

hisp_plot = plot_df[plot_df["reporter_eth_group"] == "Hispanic"].sort_values("quarter")
nonhisp_plot = plot_df[plot_df["reporter_eth_group"] == "Non-Hispanic"].sort_values("quarter")

main_color = "#355C7D"
second_color = "#6C757D"
treat_color = "#8A8A8A"

treat_x = x_lookup[treat_q]

tick_positions = list(range(0, len(quarters), 2))
tick_labels = [str(quarters[i]).lower() for i in tick_positions]

max_share = max(hisp_plot["share_hispanic"].max(), nonhisp_plot["share_hispanic"].max())
ymax = max(0.3, np.ceil((max_share + 0.03) * 10) / 10)
ymax = min(ymax, 1.0)
yticks = np.arange(0, ymax + 0.001, 0.1)

fig, ax = plt.subplots(figsize=(6.8, 4.6))

ax.plot(hisp_plot["x"], hisp_plot["share_hispanic"], color=main_color, marker="o", markersize=4.2, linewidth=1.4, label="Hispanic reporters")
ax.plot(nonhisp_plot["x"], nonhisp_plot["share_hispanic"], color=second_color, marker="s", markersize=4.0, linewidth=1.3, label="Non-Hispanic reporters")
ax.axvline(treat_x, color=treat_color, linestyle=(0, (4, 3)), linewidth=1.0)

ax.set_xlim(-0.4, len(quarters) - 0.6)
ax.set_ylim(0.0, ymax)
ax.set_yticks(yticks)
ax.yaxis.set_major_formatter(FuncFormatter(share_tick_formatter))

ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=0, ha="center")

ax.set_ylabel("Share of arrestees that are Hispanic", fontsize=13)
ax.set_xlabel("Quarter and Year", fontsize=13)
ax.legend(loc="best", fontsize=11, handlelength=2.4)

style_axis(ax)
fig.tight_layout()

comparison_png = os.path.join(figure_folder, "hispanic_arrestee_share_by_reporter_ethnicity.png")
comparison_pdf = os.path.join(figure_folder, "hispanic_arrestee_share_by_reporter_ethnicity.pdf")

fig.savefig(comparison_png, dpi=600, bbox_inches="tight")
fig.savefig(comparison_pdf, bbox_inches="tight")
plt.close(fig)


print()
print("STEP 11: Overall matched sample by reporter ethnicity")

for reporter in ["Hispanic", "Non-Hispanic"]:
    temp = matched[matched["reporter_eth_group"] == reporter]

    total_hispanic = int((temp["arrestee_eth_group"] == "Hispanic").sum())
    total_nonhispanic = int((temp["arrestee_eth_group"] == "Non-Hispanic").sum())
    total_unknown = int((temp["arrestee_eth_group"] == "Unknown").sum())
    total_classified = total_hispanic + total_nonhispanic

    print()
    print(reporter, "reporters:")
    print("Hispanic arrestees:", f"{total_hispanic:,}")
    print("Non-Hispanic arrestees:", f"{total_nonhispanic:,}")
    print("Unknown arrestees:", f"{total_unknown:,}")

    if total_classified > 0:
        print("Hispanic share among classified arrestees:", f"{100 * total_hispanic / total_classified:.2f}%")

print()
print("Saved figures:")
print(comparison_png)
print(comparison_pdf)

print()
print("Done.")