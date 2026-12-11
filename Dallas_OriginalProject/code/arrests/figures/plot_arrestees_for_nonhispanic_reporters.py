# Links arrest records to incidents reported by non-Hispanic complainants using incident numbers.
# Plots the quarterly Hispanic share and counts of arrestees associated with those incidents.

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

print("Reading incident-level file...")

inc = pd.read_csv(incident_file, dtype={"incidentnum": str}, low_memory=False)
inc["incidentnum"] = inc["incidentnum"].apply(clean_incidentnum)

if "eth_group" not in inc.columns:
    raise ValueError("Incident-level file must contain eth_group.")

nonhisp_incidents = set(inc.loc[inc["eth_group"] == "Non-Hispanic", "incidentnum"])

print("Reading arrests file...")

arrests = pd.read_csv(arrest_file, usecols=["arrestnumber", "incidentnum", "ararrestdate", "race", "ethnic"], dtype=str, low_memory=False)

for c in ["arrestnumber", "incidentnum", "race", "ethnic"]:
    arrests[c] = arrests[c].apply(clean_text)

arrests["incidentnum"] = arrests["incidentnum"].apply(clean_incidentnum)
arrests["ararrestdate"] = pd.to_datetime(arrests["ararrestdate"], errors="coerce")
arrests = arrests[arrests["ararrestdate"].notna()].copy()

missing_number = arrests["arrestnumber"] == "[MISSING]"
with_number = arrests.loc[~missing_number].drop_duplicates(subset=["arrestnumber"]).copy()
without_number = arrests.loc[missing_number].drop_duplicates().copy()
arrests = pd.concat([with_number, without_number], ignore_index=True)

arrests["quarter"] = arrests["ararrestdate"].dt.to_period("Q")
arrests = arrests[(arrests["quarter"] >= start_q) & (arrests["quarter"] <= end_q)].copy()
arrests["arrestee_eth_group"] = arrests.apply(lambda r: classify_arrestee(r["race"], r["ethnic"]), axis=1)

override_rows = arrests[(arrests["ethnic"] == "Hispanic or Latino") & (arrests["race"] != "Hispanic or Latino")]

print()
print("Rows where ethnic says Hispanic or Latino but race does not:", len(override_rows))

if len(override_rows) > 0:
    print(override_rows.groupby(["race", "ethnic"]).size().reset_index(name="count").sort_values("count", ascending=False).to_string(index=False))

print()
print("Weird race values:")

weird = ["NH", "[MISSING]", "Unknown", "H", "Non-Hispanic or Latino"]
weird_tab = arrests[arrests["race"].isin(weird)].groupby(["race", "ethnic"]).size().reset_index(name="count")

if len(weird_tab) > 0:
    print(weird_tab.sort_values(["race", "count"], ascending=[True, False]).to_string(index=False))

matched = arrests[arrests["incidentnum"].isin(nonhisp_incidents)].copy()

print()
print("Matched arrest rows:", f"{len(matched):,}")
print("Unique matched incidentnums:", f"{matched['incidentnum'].nunique():,}")

quarter_index = pd.period_range(start_q, end_q, freq="Q")
tab = matched.groupby(["quarter", "arrestee_eth_group"]).size().unstack(fill_value=0).reindex(quarter_index, fill_value=0)

for c in ["Hispanic", "Non-Hispanic", "Unknown"]:
    if c not in tab.columns:
        tab[c] = 0

tab["classified_total"] = tab["Hispanic"] + tab["Non-Hispanic"]
tab["all_total"] = tab["classified_total"] + tab["Unknown"]
tab["share_hispanic"] = np.where(tab["classified_total"] > 0, tab["Hispanic"] / tab["classified_total"], np.nan)

plot_df = tab.reset_index().rename(columns={"index": "quarter"})
plot_df["quarter_label"] = plot_df["quarter"].astype(str).str.lower()
plot_df["x"] = np.arange(len(plot_df))

print()
print(plot_df[["quarter_label", "Hispanic", "Non-Hispanic", "Unknown", "classified_total", "share_hispanic"]].to_string(index=False))

main_color = "#355C7D"
second_color = "#6C757D"
treat_color = "#8A8A8A"

treat_x = plot_df.loc[plot_df["quarter"] == treat_q, "x"].iloc[0]

tick_positions = plot_df["x"].iloc[::2].tolist()
tick_labels = plot_df["quarter_label"].iloc[::2].tolist()

fig, ax = plt.subplots(figsize=(6.8, 4.6))

ax.plot(plot_df["x"], plot_df["share_hispanic"], color=main_color, marker="o", markersize=4.2, linewidth=1.4)
ax.axvline(treat_x, color=treat_color, linestyle=(0, (4, 3)), linewidth=1.0)

ax.set_xlim(-0.4, len(plot_df) - 0.6)
ax.set_ylim(0.0, 0.35)
ax.set_yticks([0.0, 0.1, 0.2, 0.3])
ax.yaxis.set_major_formatter(FuncFormatter(share_tick_formatter))

ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=0, ha="center")

ax.set_ylabel("Share of arrestees that are Hispanic", fontsize=13)
ax.set_xlabel("Quarter and Year", fontsize=13)

style_axis(ax)
fig.tight_layout()

share_png = os.path.join(figure_folder, "hispanic_arrestee_share_nonhispanic_reporters.png")
share_pdf = os.path.join(figure_folder, "hispanic_arrestee_share_nonhispanic_reporters.pdf")

fig.savefig(share_png, dpi=600, bbox_inches="tight")
fig.savefig(share_pdf, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.8, 4.6))

ax.plot(plot_df["x"], plot_df["Hispanic"], color=main_color, marker="o", markersize=4.2, linewidth=1.4, label="Hispanic")
ax.plot(plot_df["x"], plot_df["Non-Hispanic"], color=second_color, marker="s", markersize=4.0, linewidth=1.3, label="Non-Hispanic")
ax.axvline(treat_x, color=treat_color, linestyle=(0, (4, 3)), linewidth=1.0)

ax.set_xlim(-0.4, len(plot_df) - 0.6)

ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=0, ha="center")

ax.set_ylabel("Number of arrestees", fontsize=13)
ax.set_xlabel("Quarter and Year", fontsize=13)
ax.legend(loc="upper left", fontsize=11, handlelength=2.4)

style_axis(ax)
fig.tight_layout()

counts_png = os.path.join(figure_folder, "arrestee_counts_nonhispanic_reporters.png")
counts_pdf = os.path.join(figure_folder, "arrestee_counts_nonhispanic_reporters.pdf")

fig.savefig(counts_png, dpi=600, bbox_inches="tight")
fig.savefig(counts_pdf, bbox_inches="tight")
plt.close(fig)

print()
print("Saved figures:")
print(share_png)
print(share_pdf)
print(counts_png)
print(counts_pdf)