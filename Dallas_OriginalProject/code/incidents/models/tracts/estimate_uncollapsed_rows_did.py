# Rebuilds the tract-quarter panel counting every retained individual-victim row rather than unique incidents.
# Checks duplicate incident numbers and geographic assignments, then estimates offense-specific DiD models.
# Compares raw row counts with unique incident counts to assess sensitivity to incident deduplication.

import pandas as pd
import numpy as np
import geopandas as gpd
import statsmodels.formula.api as smf
import os
import runpy

# =============================================================================
# SETTINGS
# =============================================================================

spt_root = os.path.join(
    "c:", os.sep, "Users", "Oscar", "Dropbox",
    "prj_py", "dallasHispanicsCalls"
)

data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

input_file = os.path.join(
    data_folder,
    "dallas_police_incidents_clean.csv"
)

classification_file = os.path.join(
    data_folder,
    "offincident_classification.py"
)

tract_file = os.path.join(
    spt_root,
    "shapefiles",
    "census_tracts_2014",
    "tl_2014_48_tract.shp"
)

place_file = os.path.join(
    spt_root,
    "shapefiles",
    "places_2014",
    "tl_2014_48_place.shp"
)

analysis_start = pd.to_datetime("2015-10-01")
analysis_end = pd.to_datetime("2018-12-31")

# Active treatment date in the two scripts you uploaded.
policy_date = pd.to_datetime("2017-02-20")

incident_points_crs = "EPSG:2276"

outcomes_to_run = [
    "All",
    "Serious",
    "Violent",
    "Property",
    "Low-level",
    "Non-criminal"
]

cols_to_use = [
    "beat",
    "x_coordinate",
    "y_cordinate",
    "reporteddate",
    "compethnicity",
    "offincident",
    "incidentnum",
    "servnumid",
    "involvement",
    "status",
    "victimtype"
]


# =============================================================================
# FUNCTIONS
# =============================================================================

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


def get_stars(p):
    if p < 0.01:
        return "***"

    if p < 0.05:
        return "**"

    if p < 0.10:
        return "*"

    return ""


# =============================================================================
# STEP 1: LOAD OFFENSE CLASSIFICATION
# =============================================================================

print("=" * 80)
print("STEP 1: LOAD OFFENSE CLASSIFICATION")
print("=" * 80)

if not os.path.exists(classification_file):
    raise FileNotFoundError(
        "Could not find classification file: " + classification_file
    )

classification = runpy.run_path(classification_file)

violent_crime_set = set(
    clean_offincident(x)
    for x in classification["violent_crime_values"]
)

property_crime_set = set(
    clean_offincident(x)
    for x in classification["property_crime_values"]
)

low_level_offense_set = set(
    clean_offincident(x)
    for x in classification["low_level_offense_values"]
)

non_criminal_incident_set = set(
    clean_offincident(x)
    for x in classification["non_criminal_incident_values"]
)

all_other_offincident_set = set(
    clean_offincident(x)
    for x in classification["all_other_offincident_values"]
)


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


print("Violent offense values:", len(violent_crime_set))
print("Property offense values:", len(property_crime_set))
print("Low-level offense values:", len(low_level_offense_set))
print("Non-criminal offense values:", len(non_criminal_incident_set))


# =============================================================================
# STEP 2: LOAD RAW CLEANED DPD DATA
# =============================================================================

print()
print("=" * 80)
print("STEP 2: LOAD CLEANED DPD DATA")
print("=" * 80)

df = pd.read_csv(
    input_file,
    usecols=cols_to_use,
    low_memory=False
)

print("Rows in clean file:", f"{len(df):,}")
print(
    "Unique incident numbers:",
    f"{df['incidentnum'].nunique():,}"
)


# =============================================================================
# STEP 3: BASIC CLEANING AND ANALYSIS WINDOW
# =============================================================================

print()
print("=" * 80)
print("STEP 3: BASIC CLEANING")
print("=" * 80)

df["incidentnum_clean"] = df["incidentnum"].apply(clean_text)

df = df[
    df["incidentnum_clean"] != "[MISSING]"
].copy()

df["reporteddate"] = pd.to_datetime(
    df["reporteddate"],
    errors="coerce"
)

df = df[
    df["reporteddate"].notna()
].copy()

df = df[
    (df["reporteddate"] >= analysis_start) &
    (df["reporteddate"] <= analysis_end)
].copy()

print("Rows in analysis window:", f"{len(df):,}")
print(
    "Unique incident numbers in analysis window:",
    f"{df['incidentnum_clean'].nunique():,}"
)
print(
    "Date range:",
    df["reporteddate"].min(),
    "to",
    df["reporteddate"].max()
)


# =============================================================================
# STEP 4: INDIVIDUAL-VICTIM RESTRICTION
# =============================================================================

print()
print("=" * 80)
print("STEP 4: INDIVIDUAL-VICTIM RESTRICTION")
print("=" * 80)

df["victimtype_clean"] = df["victimtype"].apply(clean_text)

print()
print("Victim types before restriction:")
print(
    df.groupby("victimtype_clean")
    .agg(
        rows=("incidentnum_clean", "size"),
        unique_incidents=("incidentnum_clean", "nunique")
    )
    .sort_values("rows", ascending=False)
    .to_string()
)

df = df[
    df["victimtype_clean"] == "Individual"
].copy()

print()
print(
    "Rows after victimtype == Individual:",
    f"{len(df):,}"
)
print(
    "Unique incidents:",
    f"{df['incidentnum_clean'].nunique():,}"
)


# =============================================================================
# STEP 5: COORDINATES
# =============================================================================

print()
print("=" * 80)
print("STEP 5: CLEAN COORDINATES")
print("=" * 80)

df["x_coordinate"] = pd.to_numeric(
    df["x_coordinate"],
    errors="coerce"
)

df["y_cordinate"] = pd.to_numeric(
    df["y_cordinate"],
    errors="coerce"
)

df = df[
    df["x_coordinate"].notna() &
    df["y_cordinate"].notna()
].copy()

print(
    "Rows with usable coordinates:",
    f"{len(df):,}"
)
print(
    "Unique incidents with usable coordinates:",
    f"{df['incidentnum_clean'].nunique():,}"
)


# =============================================================================
# STEP 6: ETHNICITY
# =============================================================================

print()
print("=" * 80)
print("STEP 6: ETHNICITY RESTRICTION")
print("=" * 80)

df["eth_group"] = df["compethnicity"].apply(
    make_eth_group
)

print()
print("Ethnicity values before restriction:")
print(
    df["eth_group"]
    .value_counts(dropna=False)
    .to_string()
)

df = df[
    df["eth_group"].isin(
        ["Hispanic", "Non-Hispanic"]
    )
].copy()

print()
print(
    "Rows with Hispanic or Non-Hispanic ethnicity:",
    f"{len(df):,}"
)
print(
    "Unique incidents:",
    f"{df['incidentnum_clean'].nunique():,}"
)


# =============================================================================
# STEP 7: DROP MIXED-ETHNICITY INCIDENT NUMBERS
# =============================================================================

print()
print("=" * 80)
print("STEP 7: DROP MIXED-ETHNICITY INCIDENT NUMBERS")
print("=" * 80)

eth_counts = (
    df.groupby("incidentnum_clean")["eth_group"]
    .nunique()
)

mixed_ids = set(
    eth_counts[
        eth_counts > 1
    ].index
)

print(
    "Mixed Hispanic/Non-Hispanic incident numbers:",
    f"{len(mixed_ids):,}"
)

df = df[
    ~df["incidentnum_clean"].isin(mixed_ids)
].copy()

print(
    "Rows after dropping mixed incidents:",
    f"{len(df):,}"
)
print(
    "Unique incident numbers:",
    f"{df['incidentnum_clean'].nunique():,}"
)


# =============================================================================
# STEP 8: CLASSIFY EVERY ROW
# =============================================================================

print()
print("=" * 80)
print("STEP 8: CLASSIFY EVERY RETAINED ROW")
print("=" * 80)

df["offincident_clean"] = df["offincident"].apply(
    clean_offincident
)

df["offense_group"] = df["offincident_clean"].apply(
    classify_offincident
)

df["serious_crime"] = df["offense_group"].isin(
    ["Violent", "Property"]
)

df["beat_clean"] = df["beat"].apply(clean_text)
df["involvement_clean"] = df["involvement"].apply(clean_text)
df["servnumid_clean"] = df["servnumid"].apply(clean_text)
df["status_clean"] = df["status"].apply(clean_text)

print()
print("ROW-LEVEL offense classification:")
print(
    df["offense_group"]
    .value_counts(dropna=False)
    .to_string()
)

print()
print(
    "Serious-crime rows:",
    f"{df['serious_crime'].sum():,}"
)

print()
print("IMPORTANT: NO GROUPBY/COLLAPSE BY INCIDENTNUM IS PERFORMED.")
print(
    "Rows being sent to the spatial join:",
    f"{len(df):,}"
)
print(
    "Unique incident numbers among those rows:",
    f"{df['incidentnum_clean'].nunique():,}"
)
print(
    "Average retained rows per incident:",
    f"{len(df) / df['incidentnum_clean'].nunique():.3f}"
)


# =============================================================================
# STEP 9: DUPLICATION DIAGNOSTICS BEFORE SPATIAL JOIN
# =============================================================================

print()
print("=" * 80)
print("STEP 9: ROW MULTIPLICITY DIAGNOSTICS")
print("=" * 80)

rows_per_incident = (
    df.groupby("incidentnum_clean")
    .size()
)

print()
print("Rows per incident:")
print(
    rows_per_incident.describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    ).round(3).to_string()
)

print()
print(
    "Incident numbers with >1 retained row:",
    f"{(rows_per_incident > 1).sum():,}"
)

print(
    "Share of incident numbers with >1 retained row:",
    f"{100 * (rows_per_incident > 1).mean():.2f}%"
)

offenses_per_incident = (
    df.groupby("incidentnum_clean")["offense_group"]
    .nunique()
)

print(
    "Incident numbers appearing in >1 offense group:",
    f"{(offenses_per_incident > 1).sum():,}"
)

coordinate_pairs_per_incident = (
    df.groupby("incidentnum_clean")
    .apply(
        lambda x: x[
            ["x_coordinate", "y_cordinate"]
        ].drop_duplicates().shape[0],
        include_groups=False
    )
)

print(
    "Incident numbers with >1 coordinate pair:",
    f"{(coordinate_pairs_per_incident > 1).sum():,}"
)


# =============================================================================
# STEP 10: READ DALLAS GEOGRAPHIES
# =============================================================================

print()
print("=" * 80)
print("STEP 10: READ CENSUS TRACTS AND DALLAS BOUNDARY")
print("=" * 80)

tracts = gpd.read_file(tract_file)
places = gpd.read_file(place_file)

print("Tract CRS:", tracts.crs)
print("Place CRS:", places.crs)

dallas = places[
    places["NAME"].astype(str).str.upper() == "DALLAS"
].copy()

if len(dallas) == 0:
    raise ValueError(
        "Could not find Dallas using NAME == 'Dallas'."
    )

dallas = dallas.to_crs(tracts.crs)

dallas_union = dallas.geometry.union_all()

tracts_dallas = tracts[
    tracts.geometry.intersects(dallas_union)
].copy()

tracts_dallas = tracts_dallas[
    [
        "GEOID",
        "STATEFP",
        "COUNTYFP",
        "TRACTCE",
        "NAMELSAD",
        "geometry"
    ]
].copy()

tracts_dallas = tracts_dallas.rename(
    columns={"GEOID": "tract_geoid"}
)

tracts_dallas["tract_geoid"] = (
    tracts_dallas["tract_geoid"]
    .astype(str)
    .str.zfill(11)
)

print("Texas tracts:", f"{len(tracts):,}")
print(
    "Tracts intersecting Dallas place:",
    f"{len(tracts_dallas):,}"
)


# =============================================================================
# STEP 11: SPATIAL JOIN EVERY ROW
# =============================================================================

print()
print("=" * 80)
print("STEP 11: SPATIAL JOIN EVERY INDIVIDUAL-VICTIM ROW")
print("=" * 80)

points = gpd.GeoDataFrame(
    df.copy(),
    geometry=gpd.points_from_xy(
        df["x_coordinate"],
        df["y_cordinate"]
    ),
    crs=incident_points_crs
)

points = points.to_crs(
    tracts_dallas.crs
)

points_joined = gpd.sjoin(
    points,
    tracts_dallas[
        ["tract_geoid", "NAMELSAD", "geometry"]
    ],
    how="left",
    predicate="within"
)

points_joined = points_joined.drop(
    columns=["index_right"],
    errors="ignore"
)

total_rows = len(points_joined)
matched_rows = points_joined[
    "tract_geoid"
].notna().sum()

unmatched_rows = points_joined[
    "tract_geoid"
].isna().sum()

print("Rows before tract restriction:", f"{total_rows:,}")
print("Rows matched to tract:", f"{matched_rows:,}")
print("Rows not matched:", f"{unmatched_rows:,}")

if total_rows > 0:
    print(
        "Percent matched:",
        f"{100 * matched_rows / total_rows:.2f}%"
    )

points_joined = points_joined[
    points_joined["tract_geoid"].notna()
].copy()

points_joined["tract_geoid"] = (
    points_joined["tract_geoid"]
    .astype(str)
    .str.zfill(11)
)


# =============================================================================
# STEP 12: CHECK WHETHER SAME INCIDENT APPEARS IN MULTIPLE TRACTS
# =============================================================================

print()
print("=" * 80)
print("STEP 12: POST-JOIN INCIDENT GEOGRAPHY DIAGNOSTICS")
print("=" * 80)

tracts_per_incident = (
    points_joined.groupby(
        "incidentnum_clean"
    )["tract_geoid"]
    .nunique()
)

multi_tract_incidents = (
    tracts_per_incident > 1
).sum()

print(
    "Unique incident numbers after tract join:",
    f"{points_joined['incidentnum_clean'].nunique():,}"
)

print(
    "Incident numbers assigned to >1 tract across their rows:",
    f"{multi_tract_incidents:,}"
)

print(
    "Share assigned to >1 tract:",
    f"{100 * (tracts_per_incident > 1).mean():.3f}%"
)


# =============================================================================
# STEP 13: CREATE ROW-LEVEL TIME VARIABLES
# =============================================================================

print()
print("=" * 80)
print("STEP 13: CREATE TIME VARIABLES")
print("=" * 80)

row_level = pd.DataFrame(
    points_joined.drop(
        columns=["geometry"]
    )
)

row_level["month"] = (
    row_level["reporteddate"]
    .dt.to_period("M")
    .astype(str)
)

row_level["quarter"] = (
    row_level["reporteddate"]
    .dt.to_period("Q")
    .astype(str)
)

row_level["quarter_date"] = (
    row_level["reporteddate"]
    .dt.to_period("Q")
    .dt.start_time
)

row_level["post"] = (
    row_level["quarter_date"] >= policy_date
).astype(int)

print(
    "Final retained ROWS:",
    f"{len(row_level):,}"
)

print(
    "Final unique incident numbers:",
    f"{row_level['incidentnum_clean'].nunique():,}"
)

print(
    "Final rows per incident:",
    f"{len(row_level) / row_level['incidentnum_clean'].nunique():.3f}"
)


# =============================================================================
# STEP 14: BUILD ROW-COUNT PANEL
# =============================================================================

print()
print("=" * 80)
print("STEP 14: BUILD ROW-COUNT PANEL")
print("=" * 80)

# -------------------------------------------------------------------------
# IMPORTANT DIFFERENCE FROM THE ORIGINAL SCRIPT:
#
# The original script used:
#
#     incident_count=("incidentnum", "nunique")
#
# Here we use .size(), so EVERY RETAINED ROW contributes one unit.
# -------------------------------------------------------------------------

category_counts = (
    row_level.groupby(
        [
            "tract_geoid",
            "quarter",
            "quarter_date",
            "eth_group",
            "offense_group"
        ]
    )
    .size()
    .reset_index(
        name="incident_count"
    )
)

category_counts = category_counts.rename(
    columns={
        "offense_group": "outcome_group"
    }
)

serious_counts = (
    row_level[
        row_level["serious_crime"]
    ]
    .groupby(
        [
            "tract_geoid",
            "quarter",
            "quarter_date",
            "eth_group"
        ]
    )
    .size()
    .reset_index(
        name="incident_count"
    )
)

serious_counts["outcome_group"] = "Serious"

all_counts = (
    row_level.groupby(
        [
            "tract_geoid",
            "quarter",
            "quarter_date",
            "eth_group"
        ]
    )
    .size()
    .reset_index(
        name="incident_count"
    )
)

all_counts["outcome_group"] = "All"

panel_counts = pd.concat(
    [
        all_counts,
        serious_counts,
        category_counts
    ],
    ignore_index=True
)


# =============================================================================
# STEP 15: CREATE BALANCED PANEL
# =============================================================================

tract_geoid_list = sorted(
    tracts_dallas[
        "tract_geoid"
    ]
    .dropna()
    .unique()
    .tolist()
)

eth_groups = [
    "Hispanic",
    "Non-Hispanic"
]

outcome_groups = [
    "All",
    "Serious",
    "Violent",
    "Property",
    "Low-level",
    "Non-criminal",
    "All other",
    "Unclassified"
]

quarters = pd.period_range(
    start=analysis_start.to_period("Q"),
    end=analysis_end.to_period("Q"),
    freq="Q"
)

quarter_lookup = pd.DataFrame({
    "quarter": quarters.astype(str),
    "quarter_date": quarters.to_timestamp()
})

full_index = pd.MultiIndex.from_product(
    [
        tract_geoid_list,
        quarter_lookup["quarter"].tolist(),
        eth_groups,
        outcome_groups
    ],
    names=[
        "tract_geoid",
        "quarter",
        "eth_group",
        "outcome_group"
    ]
).to_frame(index=False)

full_index = full_index.merge(
    quarter_lookup,
    on="quarter",
    how="left"
)

panel = full_index.merge(
    panel_counts,
    on=[
        "tract_geoid",
        "quarter",
        "quarter_date",
        "eth_group",
        "outcome_group"
    ],
    how="left"
)

panel["incident_count"] = (
    panel["incident_count"]
    .fillna(0)
    .astype(int)
)

panel["log_incident_count"] = np.log1p(
    panel["incident_count"]
)

panel["hispanic"] = (
    panel["eth_group"] == "Hispanic"
).astype(int)

panel["post"] = (
    panel["quarter_date"] >= policy_date
).astype(int)

panel["did"] = (
    panel["hispanic"] *
    panel["post"]
)

panel["tract_eth_fe"] = (
    panel["tract_geoid"].astype(str) +
    "_" +
    panel["eth_group"].astype(str)
)

print("Balanced panel observations:", f"{len(panel):,}")
print(
    "Balanced panel tracts:",
    f"{panel['tract_geoid'].nunique():,}"
)
print(
    "Balanced panel tract x ethnicity groups:",
    f"{panel['tract_eth_fe'].nunique():,}"
)
print(
    "Quarter range:",
    panel["quarter"].min(),
    "to",
    panel["quarter"].max()
)


# =============================================================================
# STEP 16: COMPARE ROW COUNTS TO UNIQUE INCIDENT COUNTS
# =============================================================================

print()
print("=" * 80)
print("STEP 16: HOW DIFFERENT IS ROW COUNTING FROM INCIDENT COUNTING?")
print("=" * 80)

comparison = (
    row_level.groupby(
        ["eth_group"]
    )
    .agg(
        retained_rows=("incidentnum_clean", "size"),
        unique_incidents=("incidentnum_clean", "nunique")
    )
    .reset_index()
)

comparison["rows_per_unique_incident"] = (
    comparison["retained_rows"] /
    comparison["unique_incidents"]
)

print()
print(comparison.to_string(
    index=False,
    formatters={
        "rows_per_unique_incident": lambda x: f"{x:.3f}"
    }
))

overall_rows_per_incident = (
    len(row_level) /
    row_level["incidentnum_clean"].nunique()
)

print()
print(
    "Overall rows per unique incident:",
    f"{overall_rows_per_incident:.3f}"
)


# =============================================================================
# STEP 17: RUN DID REGRESSIONS
# =============================================================================

print()
print("=" * 80)
print("STEP 17: RUN DID REGRESSIONS")
print("=" * 80)

results_rows = []

for outcome in outcomes_to_run:

    print()
    print("-" * 80)
    print("Outcome:", outcome)
    print("-" * 80)

    reg_df = panel[
        panel["outcome_group"] == outcome
    ].copy()

    reg_df = reg_df[
        reg_df["log_incident_count"].notna() &
        reg_df["did"].notna() &
        reg_df["tract_eth_fe"].notna() &
        reg_df["quarter"].notna() &
        reg_df["tract_geoid"].notna()
    ].copy()

    formula = (
        "log_incident_count ~ "
        "did + C(tract_eth_fe) + C(quarter)"
    )

    model = smf.ols(
        formula=formula,
        data=reg_df
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": reg_df["tract_geoid"]
        }
    )

    coef = model.params["did"]
    se = model.bse["did"]
    pval = model.pvalues["did"]
    n = int(model.nobs)
    clusters = reg_df["tract_geoid"].nunique()
    r2 = model.rsquared
    approx_pct = 100 * (
        np.exp(coef) - 1
    )

    star_text = get_stars(pval)

    results_rows.append({
        "outcome": outcome,
        "coef": coef,
        "coef_with_stars": f"{coef:.3f}{star_text}",
        "se": se,
        "se_parentheses": f"({se:.3f})",
        "p_value": pval,
        "approx_percent_change": approx_pct,
        "n": n,
        "clusters": clusters,
        "r_squared": r2
    })

    print(
        "Coefficient:",
        f"{coef:.6f}"
    )
    print(
        "SE:",
        f"{se:.6f}"
    )
    print(
        "p-value:",
        f"{pval:.6f}"
    )
    print(
        "Approx. pct. change:",
        f"{approx_pct:.2f}%"
    )
    print(
        "N:",
        f"{n:,}"
    )
    print(
        "Clusters:",
        f"{clusters:,}"
    )
    print(
        "R-squared:",
        f"{r2:.6f}"
    )


# =============================================================================
# STEP 18: SUMMARY
# =============================================================================

results = pd.DataFrame(
    results_rows
)

print()
print("=" * 80)
print("SUMMARY RESULTS")
print("=" * 80)

print(
    results[
        [
            "outcome",
            "coef_with_stars",
            "se_parentheses",
            "approx_percent_change",
            "n",
            "clusters",
            "r_squared"
        ]
    ].to_string(
        index=False,
        formatters={
            "approx_percent_change":
                lambda x: f"{x:.2f}",
            "r_squared":
                lambda x: f"{x:.3f}"
        }
    )
)


# =============================================================================
# STEP 19: LATEX TABLE
# =============================================================================

def get_result(outcome):
    return results[
        results["outcome"] == outcome
    ].iloc[0]


all_row = get_result("All")
serious_row = get_result("Serious")
violent_row = get_result("Violent")
property_row = get_result("Property")
low_row = get_result("Low-level")
noncrim_row = get_result("Non-criminal")

policy_quarter = policy_date.to_period("Q")

print()
print("=" * 80)
print("LATEX TABLE")
print("=" * 80)

latex_table = rf"""
\begin{{table}}[!htbp]
\centering
\caption{{Effect of Trump-Era Enforcement on Hispanic Police Reporting: Uncollapsed DPD Rows}}
\label{{tab:did_results_tract_uncollapsed}}
\begin{{threeparttable}}
\begin{{tabular}}{{lcccccc}}
\toprule
 & (1) & (2) & (3) & (4) & (5) & (6) \\
 & All & Serious & Violent & Property & Low-level & Non-criminal \\
\midrule
$Hispanic \times Post$
 & {all_row["coef_with_stars"]}
 & {serious_row["coef_with_stars"]}
 & {violent_row["coef_with_stars"]}
 & {property_row["coef_with_stars"]}
 & {low_row["coef_with_stars"]}
 & {noncrim_row["coef_with_stars"]} \\
 & {all_row["se_parentheses"]}
 & {serious_row["se_parentheses"]}
 & {violent_row["se_parentheses"]}
 & {property_row["se_parentheses"]}
 & {low_row["se_parentheses"]}
 & {noncrim_row["se_parentheses"]} \\
\addlinespace
Approx. pct. change
 & {all_row["approx_percent_change"]:.2f}
 & {serious_row["approx_percent_change"]:.2f}
 & {violent_row["approx_percent_change"]:.2f}
 & {property_row["approx_percent_change"]:.2f}
 & {low_row["approx_percent_change"]:.2f}
 & {noncrim_row["approx_percent_change"]:.2f} \\
\midrule
Observations
 & {all_row["n"]:,}
 & {serious_row["n"]:,}
 & {violent_row["n"]:,}
 & {property_row["n"]:,}
 & {low_row["n"]:,}
 & {noncrim_row["n"]:,} \\
$R^2$
 & {all_row["r_squared"]:.3f}
 & {serious_row["r_squared"]:.3f}
 & {violent_row["r_squared"]:.3f}
 & {property_row["r_squared"]:.3f}
 & {low_row["r_squared"]:.3f}
 & {noncrim_row["r_squared"]:.3f} \\
Tract-by-ethnicity FE
 & Yes & Yes & Yes & Yes & Yes & Yes \\
Quarter FE
 & Yes & Yes & Yes & Yes & Yes & Yes \\
Clustered SEs
 & Tract & Tract & Tract & Tract & Tract & Tract \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item \textit{{Notes:}} The dependent variable is
$\log(1+\text{{Rows}}_{{gct}})$, where $g$ indexes complainant ethnicity,
$c$ indexes Census tract, and $t$ indexes quarter. Unlike the baseline
incident-level construction, the underlying Dallas Police Department data
are not collapsed to one observation per incident number. Each retained
individual-victim row is spatially assigned to a Census tract, classified
according to its own reported offense, and counted separately when
constructing the tract-by-ethnicity-by-quarter outcome. Serious rows are
those classified as violent or property offenses. The coefficient is on
Hispanic complainants interacted with the post period beginning in
{policy_quarter}. The sample covers 2015Q4 through 2018Q4. All models
include tract-by-ethnicity and quarter fixed effects. Standard errors are
clustered by Census tract. Approximate percentage changes are calculated
as $100[\exp(\hat{{\beta}})-1]$.
$^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

print(latex_table)


# =============================================================================
# STEP 20: FINAL DIAGNOSTICS
# =============================================================================

print()
print("=" * 80)
print("FINAL DIAGNOSTICS")
print("=" * 80)

print(
    "Analysis window:",
    analysis_start.date(),
    "to",
    analysis_end.date()
)

print(
    "Treatment begins:",
    policy_quarter
)

print(
    "Rows entering panel aggregation:",
    f"{len(row_level):,}"
)

print(
    "Unique incident numbers represented:",
    f"{row_level['incidentnum_clean'].nunique():,}"
)

print(
    "Rows per unique incident:",
    f"{overall_rows_per_incident:.3f}"
)

print(
    "Incident numbers represented in multiple tracts:",
    f"{multi_tract_incidents:,}"
)

print()
print("Done.")