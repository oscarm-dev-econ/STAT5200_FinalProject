# Measures missingness in ethnicity, coordinates, police beats, and offense information in the incident data.
# Examines how missingness changes across quarters and offense categories, saving diagnostic figures.

import os
import runpy
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
figures_folder = os.path.join(spt_root, "figures")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")
classification_file = os.path.join(data_folder, "offincident_classification.py")

figure_output_folder = os.path.join(figures_folder, "missingness_diagnostics")
os.makedirs(figure_output_folder, exist_ok=True)

analysis_start = pd.to_datetime("2015-10-01")
analysis_end_exclusive = pd.to_datetime("2019-01-01")

policy_quarter = "2017Q1"

id_col = "incidentnum"
date_col = "reporteddate"
eth_col = "compethnicity"
off_col = "offincident"
beat_col = "beat"
x_col = "x_coordinate"
y_col = "y_cordinate"

cols_to_use = [
    id_col,
    date_col,
    eth_col,
    off_col,
    beat_col,
    x_col,
    y_col
]

outcomes_to_plot = ["Serious", "Violent", "Property", "Low-level", "Non-criminal"]

colors = {
    "Serious": "#2F5D7C",
    "Violent": "#5B8FA8",
    "Property": "#5F8D4E",
    "Low-level": "#B75D4A",
    "Non-criminal": "#7A5FA8",
    "Ethnicity": "#2F5D7C",
    "Coordinates": "#B75D4A",
    "Beat": "#5F8D4E",
    "Offense": "#7A7A7A"
}

markers = {
    "Serious": "o",
    "Violent": "s",
    "Property": "^",
    "Low-level": "D",
    "Non-criminal": "P",
    "Ethnicity": "o",
    "Coordinates": "s",
    "Beat": "^",
    "Offense": "D"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 11,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.edgecolor": "0.20",
    "axes.linewidth": 1.1,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

line_width = 2.4
marker_size = 5.8

def clean_text(x):
    if pd.isna(x):
        return "[MISSING]"
    x = str(x).strip()
    if x == "":
        return "[MISSING]"
    return x

def clean_offincident(x):
    if pd.isna(x):
        return "[MISSING]"
    x = str(x).strip().upper()
    if x == "":
        return "[MISSING]"
    return x

def make_eth_group(x):
    if pd.isna(x):
        return np.nan

    x = str(x).strip()

    if x == "Hispanic or Latino":
        return "Hispanic"

    if x == "Non-Hispanic or Latino":
        return "Non-Hispanic"

    return np.nan

def mode_or_missing(x):
    x = x.dropna().astype(str).str.strip()
    x = x[x != ""]

    if len(x) == 0:
        return "[MISSING]"

    return x.mode().iloc[0]

print("=" * 100)
print("READING OFFINCIDENT CLASSIFICATION")
print("=" * 100)

if not os.path.exists(classification_file):
    raise FileNotFoundError("Could not find offincident_classification.py here: " + classification_file)

classification = runpy.run_path(classification_file)

violent_crime_set = set([clean_offincident(x) for x in classification["violent_crime_values"]])
property_crime_set = set([clean_offincident(x) for x in classification["property_crime_values"]])
low_level_offense_set = set([clean_offincident(x) for x in classification["low_level_offense_values"]])
non_criminal_incident_set = set([clean_offincident(x) for x in classification["non_criminal_incident_values"]])
all_other_offincident_set = set([clean_offincident(x) for x in classification["all_other_offincident_values"]])

def classify_offincident(x):
    x = clean_offincident(x)

    if x in violent_crime_set:
        return "Violent"

    if x in property_crime_set:
        return "Property"

    if x in low_level_offense_set:
        return "Low-level"

    if x in non_criminal_incident_set:
        return "Non-criminal"

    if x in all_other_offincident_set:
        return "All other"

    return "Unclassified"

severity_order = {
    "Violent": 1,
    "Property": 2,
    "Low-level": 3,
    "Non-criminal": 4,
    "All other": 5,
    "Unclassified": 6
}

severity_names = {
    1: "Violent",
    2: "Property",
    3: "Low-level",
    4: "Non-criminal",
    5: "All other",
    6: "Unclassified"
}

print()
print("=" * 100)
print("READING CLEAN INCIDENT FILE")
print("=" * 100)

available_cols = pd.read_csv(input_file, nrows=0).columns.tolist()
missing_cols = [c for c in cols_to_use if c not in available_cols]

if len(missing_cols) > 0:
    raise ValueError("These required columns are missing from the clean file: " + ", ".join(missing_cols))

df = pd.read_csv(input_file, usecols=cols_to_use, low_memory=False)

print("Raw rows read:", f"{len(df):,}")

df[id_col + "_clean"] = df[id_col].apply(clean_text)
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

df = df[
    df[date_col].notna()
    & (df[date_col] >= analysis_start)
    & (df[date_col] < analysis_end_exclusive)
].copy()

df["quarter"] = df[date_col].dt.to_period("Q").astype(str)
df["quarter_date"] = df[date_col].dt.to_period("Q").dt.start_time

df[eth_col + "_clean"] = df[eth_col].apply(clean_text)
df["eth_group_row"] = df[eth_col].apply(make_eth_group)

df[off_col + "_clean"] = df[off_col].apply(clean_offincident)
df["offense_group_row"] = df[off_col + "_clean"].apply(classify_offincident)
df["severity_rank"] = df["offense_group_row"].map(severity_order)

df[beat_col + "_clean"] = df[beat_col].apply(clean_text)

df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
df[y_col] = pd.to_numeric(df[y_col], errors="coerce")

df["valid_incidentnum"] = df[id_col + "_clean"] != "[MISSING]"
df["valid_ethnicity_row"] = df["eth_group_row"].isin(["Hispanic", "Non-Hispanic"])
df["valid_beat"] = df[beat_col + "_clean"] != "[MISSING]"
df["valid_coords"] = (
    df[x_col].notna()
    & df[y_col].notna()
    & (df[x_col] > 0)
    & (df[y_col] > 0)
)
df["valid_offincident"] = df[off_col + "_clean"] != "[MISSING]"

print("Rows in analysis window:", f"{len(df):,}")
print("First date:", df[date_col].min())
print("Last date:", df[date_col].max())
print("Quarters:", ", ".join(sorted(df["quarter"].unique().tolist())))

print()
print("=" * 100)
print("BUILDING RAW ROW DATA-QUALITY DIAGNOSTICS")
print("=" * 100)

raw_q = (
    df.groupby("quarter")
    .agg(
        raw_rows=(id_col + "_clean", "size"),
        unique_incidentnums=(id_col + "_clean", "nunique"),
        valid_incidentnum_rows=("valid_incidentnum", "sum"),
        valid_ethnicity_rows=("valid_ethnicity_row", "sum"),
        valid_beat_rows=("valid_beat", "sum"),
        valid_coord_rows=("valid_coords", "sum"),
        valid_offincident_rows=("valid_offincident", "sum")
    )
    .reset_index()
)

for col in [
    "valid_incidentnum_rows",
    "valid_ethnicity_rows",
    "valid_beat_rows",
    "valid_coord_rows",
    "valid_offincident_rows"
]:
    raw_q[col.replace("_rows", "_pct")] = 100 * raw_q[col] / raw_q["raw_rows"]

raw_q["missing_or_invalid_ethnicity_pct"] = 100 - raw_q["valid_ethnicity_pct"]
raw_q["missing_or_invalid_coord_pct"] = 100 - raw_q["valid_coord_pct"]
raw_q["missing_or_invalid_beat_pct"] = 100 - raw_q["valid_beat_pct"]
raw_q["missing_or_invalid_offincident_pct"] = 100 - raw_q["valid_offincident_pct"]

print(raw_q.to_string(index=False))

print()
print("=" * 100)
print("BUILDING ONE-ROW-PER-INCIDENTNUM FILE IN MEMORY")
print("=" * 100)

df_for_incidents = df[df["valid_incidentnum"]].copy()

eth_counts = (
    df_for_incidents[df_for_incidents["valid_ethnicity_row"]]
    .groupby(id_col + "_clean")["eth_group_row"]
    .nunique()
    .reset_index(name="unique_eth_group_count")
)

incident_level = (
    df_for_incidents
    .groupby(id_col + "_clean")
    .agg(
        reporteddate=(date_col, "min"),
        row_count=(id_col + "_clean", "size"),
        eth_group=("eth_group_row", mode_or_missing),
        valid_coord_any=("valid_coords", "max"),
        valid_beat_any=("valid_beat", "max"),
        valid_offincident_any=("valid_offincident", "max"),
        severity_rank=("severity_rank", "min")
    )
    .reset_index()
)

incident_level = incident_level.rename(columns={id_col + "_clean": "incidentnum"})

incident_level["quarter"] = incident_level["reporteddate"].dt.to_period("Q").astype(str)
incident_level["quarter_date"] = incident_level["reporteddate"].dt.to_period("Q").dt.start_time

incident_level = incident_level.merge(
    eth_counts,
    left_on="incidentnum",
    right_on=id_col + "_clean",
    how="left"
)

incident_level = incident_level.drop(columns=[id_col + "_clean"], errors="ignore")
incident_level["unique_eth_group_count"] = incident_level["unique_eth_group_count"].fillna(0).astype(int)

incident_level["mixed_hisp_nonhisp"] = incident_level["unique_eth_group_count"] > 1
incident_level.loc[incident_level["mixed_hisp_nonhisp"], "eth_group"] = "Mixed Hispanic/Non-Hispanic"
incident_level.loc[incident_level["unique_eth_group_count"] == 0, "eth_group"] = "[MISSING]"

incident_level["offense_group"] = incident_level["severity_rank"].map(severity_names)
incident_level["serious"] = incident_level["offense_group"].isin(["Violent", "Property"])
incident_level["valid_ethnicity"] = incident_level["eth_group"].isin(["Hispanic", "Non-Hispanic"])
incident_level["hispanic"] = incident_level["eth_group"] == "Hispanic"

print("Incident-level rows:", f"{len(incident_level):,}")
print("Unique incidentnums:", f"{incident_level['incidentnum'].nunique():,}")

quarters = sorted(incident_level["quarter"].dropna().unique().tolist())
quarter_pos = {q: i for i, q in enumerate(quarters)}
policy_x = quarter_pos.get(policy_quarter, None)

raw_q["x"] = raw_q["quarter"].map(quarter_pos)

missing_rows = []

for q, sub_q in incident_level.groupby("quarter"):
    rows_all = len(sub_q)
    missing_all = (~sub_q["valid_ethnicity"]).sum()

    missing_rows.append({
        "quarter": q,
        "outcome": "All",
        "missing_ethnicity_pct": 100 * missing_all / rows_all if rows_all > 0 else np.nan
    })

    sub_serious = sub_q[sub_q["serious"]]
    rows_serious = len(sub_serious)
    missing_serious = (~sub_serious["valid_ethnicity"]).sum()

    missing_rows.append({
        "quarter": q,
        "outcome": "Serious",
        "missing_ethnicity_pct": 100 * missing_serious / rows_serious if rows_serious > 0 else np.nan
    })

    for outcome in outcomes_to_plot[1:]:
        sub_o = sub_q[sub_q["offense_group"] == outcome]
        rows_o = len(sub_o)
        missing_o = (~sub_o["valid_ethnicity"]).sum()

        missing_rows.append({
            "quarter": q,
            "outcome": outcome,
            "missing_ethnicity_pct": 100 * missing_o / rows_o if rows_o > 0 else np.nan
        })

missing_by_outcome = pd.DataFrame(missing_rows)
missing_by_outcome["x"] = missing_by_outcome["quarter"].map(quarter_pos)

count_rows = []

for q, sub_q in incident_level.groupby("quarter"):
    count_rows.append({
        "quarter": q,
        "outcome": "Serious",
        "unique_incidentnums": sub_q[sub_q["serious"]]["incidentnum"].nunique()
    })

    for outcome in ["Violent", "Property", "Low-level", "Non-criminal"]:
        sub_o = sub_q[sub_q["offense_group"] == outcome]

        count_rows.append({
            "quarter": q,
            "outcome": outcome,
            "unique_incidentnums": sub_o["incidentnum"].nunique()
        })

counts_by_outcome = pd.DataFrame(count_rows)
counts_by_outcome["x"] = counts_by_outcome["quarter"].map(quarter_pos)

share_rows = []

for q, sub_q in incident_level.groupby("quarter"):
    sub_serious = sub_q[sub_q["serious"]]
    sub_serious_valid = sub_serious[sub_serious["valid_ethnicity"]]
    denom_serious = len(sub_serious_valid)
    hisp_serious = sub_serious_valid["hispanic"].sum()

    share_rows.append({
        "quarter": q,
        "outcome": "Serious",
        "hispanic_share": 100 * hisp_serious / denom_serious if denom_serious > 0 else np.nan
    })

    for outcome in ["Violent", "Property", "Low-level", "Non-criminal"]:
        sub_o = sub_q[sub_q["offense_group"] == outcome]
        sub_o_valid = sub_o[sub_o["valid_ethnicity"]]
        denom_o = len(sub_o_valid)
        hisp_o = sub_o_valid["hispanic"].sum()

        share_rows.append({
            "quarter": q,
            "outcome": outcome,
            "hispanic_share": 100 * hisp_o / denom_o if denom_o > 0 else np.nan
        })

hispanic_share_by_outcome = pd.DataFrame(share_rows)
hispanic_share_by_outcome["x"] = hispanic_share_by_outcome["quarter"].map(quarter_pos)

def format_axis(ax):
    ax.grid(axis="y", color="0.88", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", direction="out", length=4, width=1.0)
    ax.margins(x=0.015)

def format_count_axis(ax):
    format_axis(ax)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

def format_percent_axis(ax):
    format_axis(ax)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))

def format_quarter_axis(ax):
    ax.set_xticks(range(len(quarters)))
    ax.set_xticklabels(quarters, rotation=45, ha="right")

def add_policy_line(ax):
    if policy_x is not None:
        ax.axvline(policy_x, color="0.25", linestyle=":", linewidth=2.2)
        y_min, y_max = ax.get_ylim()
        ax.text(
            policy_x + 0.06,
            y_max - 0.02 * (y_max - y_min),
            "Trump / SC\n2017Q1",
            ha="left",
            va="top",
            fontsize=10.5,
            color="0.25"
        )

def add_inside_legend(ax, ncol=2):
    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=ncol,
        handlelength=2.4,
        handletextpad=0.7,
        columnspacing=1.5,
        borderaxespad=0.4
    )

def save_single_panel_figure(fig, png_path, pdf_path):
    fig.tight_layout()
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved PNG:", png_path)
    print("Saved PDF:", pdf_path)

print()
print("=" * 100)
print("CREATING FIGURE 1")
print("=" * 100)

fig, ax = plt.subplots(figsize=(10.5, 6.0))

ax.plot(
    raw_q["x"],
    raw_q["missing_or_invalid_ethnicity_pct"],
    marker=markers["Ethnicity"],
    markersize=marker_size,
    linewidth=line_width,
    color=colors["Ethnicity"],
    label="Missing/invalid ethnicity"
)

ax.plot(
    raw_q["x"],
    raw_q["missing_or_invalid_coord_pct"],
    marker=markers["Coordinates"],
    markersize=marker_size,
    linewidth=line_width,
    color=colors["Coordinates"],
    label="Missing/invalid coordinates"
)

ax.plot(
    raw_q["x"],
    raw_q["missing_or_invalid_beat_pct"],
    marker=markers["Beat"],
    markersize=marker_size,
    linewidth=line_width,
    color=colors["Beat"],
    label="Missing/invalid beat"
)

ax.plot(
    raw_q["x"],
    raw_q["missing_or_invalid_offincident_pct"],
    marker=markers["Offense"],
    markersize=marker_size,
    linewidth=line_width,
    color=colors["Offense"],
    label="Missing/invalid offense label"
)

ax.set_title("Overall Data Quality by Quarter", pad=12)
ax.set_ylabel("Percent of raw rows")
ax.set_xlabel("Quarter")
format_percent_axis(ax)
format_quarter_axis(ax)
add_policy_line(ax)
add_inside_legend(ax, ncol=2)

save_single_panel_figure(
    fig,
    os.path.join(figure_output_folder, "overall_data_quality_by_quarter.png"),
    os.path.join(figure_output_folder, "overall_data_quality_by_quarter.pdf")
)

print()
print("=" * 100)
print("CREATING FIGURE 2")
print("=" * 100)

fig, ax = plt.subplots(figsize=(10.5, 6.0))

for outcome in outcomes_to_plot:
    sub = missing_by_outcome[missing_by_outcome["outcome"] == outcome].sort_values("x")

    ax.plot(
        sub["x"],
        sub["missing_ethnicity_pct"],
        marker=markers[outcome],
        markersize=marker_size,
        linewidth=line_width,
        color=colors[outcome],
        label=outcome
    )

ax.set_title("Missing Ethnicity by Outcome Category", pad=12)
ax.set_ylabel("Percent of unique incidents")
ax.set_xlabel("Quarter")
format_percent_axis(ax)
format_quarter_axis(ax)
add_policy_line(ax)
add_inside_legend(ax, ncol=3)

save_single_panel_figure(
    fig,
    os.path.join(figure_output_folder, "missing_ethnicity_by_outcome_category.png"),
    os.path.join(figure_output_folder, "missing_ethnicity_by_outcome_category.pdf")
)

print()
print("=" * 100)
print("CREATING FIGURE 3")
print("=" * 100)

fig, ax = plt.subplots(figsize=(10.5, 6.0))

for outcome in outcomes_to_plot:
    sub = counts_by_outcome[counts_by_outcome["outcome"] == outcome].sort_values("x")

    ax.plot(
        sub["x"],
        sub["unique_incidentnums"],
        marker=markers[outcome],
        markersize=marker_size,
        linewidth=line_width,
        color=colors[outcome],
        label=outcome
    )

ax.set_title("Unique Incidents by Outcome Category", pad=12)
ax.set_ylabel("Unique incident numbers")
ax.set_xlabel("Quarter")
format_count_axis(ax)
format_quarter_axis(ax)
add_policy_line(ax)
add_inside_legend(ax, ncol=3)

save_single_panel_figure(
    fig,
    os.path.join(figure_output_folder, "unique_incidents_by_outcome_category.png"),
    os.path.join(figure_output_folder, "unique_incidents_by_outcome_category.pdf")
)

print()
print("=" * 100)
print("CREATING FIGURE 4")
print("=" * 100)

fig, ax = plt.subplots(figsize=(10.5, 6.0))

for outcome in outcomes_to_plot:
    sub = hispanic_share_by_outcome[hispanic_share_by_outcome["outcome"] == outcome].sort_values("x")

    ax.plot(
        sub["x"],
        sub["hispanic_share"],
        marker=markers[outcome],
        markersize=marker_size,
        linewidth=line_width,
        color=colors[outcome],
        label=outcome
    )

ax.set_title("Hispanic Share Among Incidents with Valid Ethnicity", pad=12)
ax.set_ylabel("Percent Hispanic")
ax.set_xlabel("Quarter")
format_percent_axis(ax)
format_quarter_axis(ax)
add_policy_line(ax)
add_inside_legend(ax, ncol=3)

save_single_panel_figure(
    fig,
    os.path.join(figure_output_folder, "hispanic_share_among_valid_ethnicity_incidents.png"),
    os.path.join(figure_output_folder, "hispanic_share_among_valid_ethnicity_incidents.pdf")
)

print()
print("=" * 100)
print("DONE")
print("=" * 100)
print("Figure folder:", figure_output_folder)