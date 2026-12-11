# Deduplicates arrests and calculates the quarterly fraction classified as Hispanic by the race field.
# Plots the Hispanic share of arrests from 2015Q3 through 2018Q4 around the 2017 policy change.

import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"

input_file = os.path.join(root, "data", "dallas_police_arrests_raw.csv")
figures_folder = os.path.join(root, "figures", "arrests")

os.makedirs(figures_folder, exist_ok=True)

output_png = os.path.join(figures_folder, "share_hispanic_arrests_by_quarter_2015q3_2018q4.png")
output_pdf = os.path.join(figures_folder, "share_hispanic_arrests_by_quarter_2015q3_2018q4.pdf")

df = pd.read_csv(input_file, dtype=str, low_memory=False)

for col in ["arrestnumber", "race", "ararrestdate"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

df = df[
    (df["arrestnumber"] != "")
    & (df["arrestnumber"] != "[MISSING]")
    & (df["ararrestdate"] != "")
    & (df["ararrestdate"] != "[MISSING]")
].copy()

df["arrest_date"] = pd.to_datetime(df["ararrestdate"], errors="coerce")
df = df[df["arrest_date"].notna()].copy()

df = df.sort_values("arrest_date").drop_duplicates(subset=["arrestnumber"], keep="first").copy()

df["quarter"] = df["arrest_date"].dt.to_period("Q")

start_q = pd.Period("2015Q3", freq="Q")
end_q = pd.Period("2018Q4", freq="Q")
all_quarters = pd.period_range(start=start_q, end=end_q, freq="Q")

df = df[(df["quarter"] >= start_q) & (df["quarter"] <= end_q)].copy()

df["is_hispanic"] = df["race"].eq("Hispanic or Latino")

quarter_counts = (
    df.groupby("quarter")
    .agg(
        total_arrests=("arrestnumber", "nunique"),
        hispanic_arrests=("is_hispanic", "sum")
    )
)

quarter_counts = quarter_counts.reindex(all_quarters, fill_value=0)
quarter_counts.index.name = "quarter"
quarter_counts = quarter_counts.reset_index()

quarter_counts["share_hispanic"] = quarter_counts["hispanic_arrests"] / quarter_counts["total_arrests"]
quarter_counts.loc[quarter_counts["total_arrests"] == 0, "share_hispanic"] = pd.NA
quarter_counts["quarter_label"] = quarter_counts["quarter"].astype(str)

plt.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 16,
    "axes.titlesize": 22,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})

fig, ax = plt.subplots(figsize=(12.5, 7.5))

line_color = "#2F5D7E"
event_color = "#444444"
grid_color = "#D0D0D0"

x = range(len(quarter_counts))

ax.plot(
    x,
    quarter_counts["share_hispanic"],
    color=line_color,
    linewidth=2.6,
    marker="o",
    markersize=6.5
)

event_idx = quarter_counts.index[quarter_counts["quarter_label"] == "2017Q1"][0]

ax.axvline(
    x=event_idx,
    color=event_color,
    linestyle=(0, (1.2, 2.0)),
    linewidth=2.3
)

ymax = quarter_counts["share_hispanic"].max()

ax.text(
    event_idx + 0.08,
    ymax * 0.985,
    "Trump / SC\n2017Q1",
    ha="left",
    va="top",
    fontsize=13,
    color=event_color
)

ax.set_title("Share of Arrests Classified as Hispanic or Latino", pad=16)
ax.set_xlabel("Quarter")
ax.set_ylabel("Share of arrests")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylim(0, 0.5)

ax.set_xticks(list(x))
ax.set_xticklabels(quarter_counts["quarter_label"], rotation=45, ha="right")

ax.grid(axis="y", color=grid_color, linewidth=1.0)
ax.set_axisbelow(True)
ax.margins(x=0.02)

for spine in ["left", "bottom"]:
    ax.spines[spine].set_linewidth(1.2)

plt.tight_layout()

fig.savefig(output_png, dpi=300, bbox_inches="tight")
fig.savefig(output_pdf, bbox_inches="tight")
plt.close(fig)