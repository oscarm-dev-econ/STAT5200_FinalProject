# Constructs the census-tract analysis sample from individual-victim incidents with usable coordinates.
# Collapses duplicate incident numbers, assigns incidents to 2014 census tracts, and classifies offenses.
# Saves the incident-level tract file, balanced tract-quarter panel, and assignment diagnostics.

import pandas as pd
import numpy as np
import geopandas as gpd
import os
import runpy

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")
classification_file = os.path.join(data_folder, "offincident_classification.py")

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

incident_output = os.path.join(data_folder, "dallas_police_incidents_incident_level_tract.csv")
panel_output = os.path.join(data_folder, "dallas_police_incidents_tract_quarter_panel.csv")
sample_output = os.path.join(output_folder, "sample_construction_counts_tract.csv")
tract_assignment_output = os.path.join(output_folder, "tract_assignment_diagnostics.csv")

os.makedirs(output_folder, exist_ok=True)

analysis_start = pd.to_datetime("2015-10-01")
analysis_end = pd.to_datetime("2018-12-31")
policy_date = pd.to_datetime("2017-02-20") # 2017-02-20

# analysis_start = pd.to_datetime("2016-01-01")
# analysis_end = pd.to_datetime("2019-12-31")
# policy_date = pd.to_datetime("2018-01-01") 

# analysis_start = pd.to_datetime("2016-01-01")
# analysis_end = pd.to_datetime("2017-12-31")
# policy_date = pd.to_datetime("2017-02-20")

# analysis_start = pd.to_datetime("2015-10-01")
# analysis_end = pd.to_datetime("2018-12-31") # SB4 - 2017Q2
# policy_date = pd.to_datetime("2017-05-07") 

analysis_start = pd.to_datetime("2015-10-01")
analysis_end = pd.to_datetime("2018-12-31") # SB4 - 2017Q4
policy_date = pd.to_datetime("2017-10-01") 

analysis_start = pd.to_datetime("2015-10-01")
analysis_end = pd.to_datetime("2018-12-31") # SB4 - 2018Q2
policy_date = pd.to_datetime("2018-04-01") 

incident_points_crs = "EPSG:2276"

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

def join_unique_values(x):
    vals = sorted(set([str(v).strip() for v in x.dropna() if str(v).strip() != ""]))

    if len(vals) == 0:
        return "[MISSING]"

    return " | ".join(vals)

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

print("Reading clean incident file...")
df = pd.read_csv(input_file, usecols=cols_to_use, low_memory=False)

sample_rows = []

sample_rows.append({
    "step": "Raw rows in clean file",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum"].nunique()
})

df["incidentnum_clean"] = df["incidentnum"].apply(clean_text)
df = df[df["incidentnum_clean"] != "[MISSING]"].copy()

sample_rows.append({
    "step": "Rows with non-missing incidentnum",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["reporteddate"] = pd.to_datetime(df["reporteddate"], errors="coerce")
df = df[df["reporteddate"].notna()].copy()

sample_rows.append({
    "step": "Rows with usable reporteddate",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df = df[(df["reporteddate"] >= analysis_start) & (df["reporteddate"] <= analysis_end)].copy()

sample_rows.append({
    "step": "Rows in analysis window",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["victimtype_clean"] = df["victimtype"].apply(clean_text)

sample_rows.append({
    "step": "Rows before victimtype restriction",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

victimtype_counts = (
    df.groupby("victimtype_clean")
    .agg(
        rows=("incidentnum_clean", "size"),
        unique_incidentnum=("incidentnum_clean", "nunique")
    )
    .reset_index()
)

for _, row in victimtype_counts.iterrows():
    sample_rows.append({
        "step": "Victimtype count before restriction: " + str(row["victimtype_clean"]),
        "rows": int(row["rows"]),
        "unique_incidentnum": int(row["unique_incidentnum"])
    })

df = df[df["victimtype_clean"] == "Individual"].copy()

sample_rows.append({
    "step": "Rows with victimtype == Individual",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["x_coordinate"] = pd.to_numeric(df["x_coordinate"], errors="coerce")
df["y_cordinate"] = pd.to_numeric(df["y_cordinate"], errors="coerce")
df = df[df["x_coordinate"].notna() & df["y_cordinate"].notna()].copy()

sample_rows.append({
    "step": "Individual-victim rows with non-missing x/y coordinates",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["involvement_clean"] = df["involvement"].apply(clean_text)

sample_rows.append({
    "step": "Individual-victim rows after keeping all involvement values, including missing",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["eth_group"] = df["compethnicity"].apply(make_eth_group)

sample_rows.append({
    "step": "Individual-victim rows before compethnicity restriction",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

valid_eth_mask = df["eth_group"].isin(["Hispanic", "Non-Hispanic"])
invalid_eth_df = df[~valid_eth_mask].copy()

sample_rows.append({
    "step": "Individual-victim rows with missing/invalid compethnicity",
    "rows": len(invalid_eth_df),
    "unique_incidentnum": invalid_eth_df["incidentnum_clean"].nunique()
})

df = df[valid_eth_mask].copy()

sample_rows.append({
    "step": "Individual-victim rows with Hispanic or Non-Hispanic compethnicity",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

eth_counts = df.groupby("incidentnum_clean")["eth_group"].nunique().reset_index(name="unique_eth_group_count")
mixed_ids = set(eth_counts[eth_counts["unique_eth_group_count"] > 1]["incidentnum_clean"])

df = df[~df["incidentnum_clean"].isin(mixed_ids)].copy()

sample_rows.append({
    "step": "Individual-victim rows after dropping mixed Hispanic/Non-Hispanic incidentnums",
    "rows": len(df),
    "unique_incidentnum": df["incidentnum_clean"].nunique()
})

df["beat_clean"] = df["beat"].apply(clean_text)
df["offincident_clean"] = df["offincident"].apply(clean_offincident)
df["offense_group_row"] = df["offincident_clean"].apply(classify_offincident)
df["severity_rank"] = df["offense_group_row"].map(severity_order)
df["servnumid_clean"] = df["servnumid"].apply(clean_text)
df["status_clean"] = df["status"].apply(clean_text)

print("Collapsing individual-victim rows to one row per incident number before tract assignment...")

incident_level_pregeo = df.groupby("incidentnum_clean").agg(
    reporteddate=("reporteddate", "min"),
    beat=("beat_clean", mode_or_missing),
    eth_group=("eth_group", mode_or_missing),
    victimtype_values=("victimtype_clean", join_unique_values),
    unique_victimtype_count=("victimtype_clean", "nunique"),
    severity_rank=("severity_rank", "min"),
    row_count=("incidentnum_clean", "size"),
    unique_servnumid_count=("servnumid_clean", "nunique"),
    unique_offincident_count=("offincident_clean", "nunique"),
    unique_involvement_count=("involvement_clean", "nunique"),
    involvement_values=("involvement_clean", join_unique_values),
    offincident_values=("offincident_clean", join_unique_values),
    status_values=("status_clean", join_unique_values),
    x_coordinate=("x_coordinate", "median"),
    y_cordinate=("y_cordinate", "median")
).reset_index()

incident_level_pregeo = incident_level_pregeo.rename(columns={"incidentnum_clean": "incidentnum"})

sample_rows.append({
    "step": "One-row-per-individual-victim incidentnum before tract assignment",
    "rows": len(incident_level_pregeo),
    "unique_incidentnum": incident_level_pregeo["incidentnum"].nunique()
})

print("Reading Texas tracts and Dallas place boundary...")
tracts = gpd.read_file(tract_file)
places = gpd.read_file(place_file)

print("Tract shapefile CRS:", tracts.crs)
print("Place shapefile CRS:", places.crs)
print("Tract columns:")
print(list(tracts.columns))
print()
print("Place columns:")
print(list(places.columns))
print()

dallas = places[places["NAME"].astype(str).str.upper() == "DALLAS"].copy()

if len(dallas) == 0:
    raise ValueError("Could not find Dallas in places shapefile using NAME == 'Dallas'.")

dallas = dallas.to_crs(tracts.crs)
dallas_union = dallas.geometry.union_all()

tracts_dallas = tracts[tracts.geometry.intersects(dallas_union)].copy()
tracts_dallas = tracts_dallas[["GEOID", "STATEFP", "COUNTYFP", "TRACTCE", "NAMELSAD", "geometry"]].copy()
tracts_dallas = tracts_dallas.rename(columns={"GEOID": "tract_geoid"})

print("Texas tracts:", len(tracts))
print("Tracts intersecting Dallas place:", len(tracts_dallas))
print()

print("Creating incident points...")
points = gpd.GeoDataFrame(
    incident_level_pregeo.copy(),
    geometry=gpd.points_from_xy(
        incident_level_pregeo["x_coordinate"],
        incident_level_pregeo["y_cordinate"]
    ),
    crs=incident_points_crs
)

points = points.to_crs(tracts_dallas.crs)

print("Spatial joining individual-victim incidents to Dallas tracts...")
points_joined = gpd.sjoin(
    points,
    tracts_dallas[["tract_geoid", "NAMELSAD", "geometry"]],
    how="left",
    predicate="within"
)

points_joined = points_joined.drop(columns=["index_right"], errors="ignore")

total_incidents = len(points_joined)
matched_incidents = points_joined["tract_geoid"].notna().sum()
unmatched_incidents = points_joined["tract_geoid"].isna().sum()

tract_diag = pd.DataFrame([
    {
        "metric": "individual_victim_incident_level_rows_before_tract_drop",
        "value": total_incidents
    },
    {
        "metric": "individual_victim_incident_level_rows_matched_to_dallas_tract",
        "value": matched_incidents
    },
    {
        "metric": "individual_victim_incident_level_rows_not_matched_to_dallas_tract",
        "value": unmatched_incidents
    },
    {
        "metric": "pct_matched_to_dallas_tract",
        "value": matched_incidents / total_incidents * 100 if total_incidents > 0 else np.nan
    },
    {
        "metric": "unique_dallas_tracts_with_individual_victim_incidents",
        "value": points_joined["tract_geoid"].nunique()
    }
])

tract_diag.to_csv(tract_assignment_output, index=False)

print("Tract assignment diagnostics:")
print(tract_diag.to_string(index=False))
print()

points_joined = points_joined[points_joined["tract_geoid"].notna()].copy()

sample_rows.append({
    "step": "Final individual-victim one-row-per-incidentnum file matched to Dallas census tract",
    "rows": len(points_joined),
    "unique_incidentnum": points_joined["incidentnum"].nunique()
})

incident_level = pd.DataFrame(points_joined.drop(columns=["geometry"]))

incident_level["offense_group"] = incident_level["severity_rank"].map(severity_names)
incident_level["serious_crime"] = incident_level["offense_group"].isin(["Violent", "Property"])
incident_level["month"] = incident_level["reporteddate"].dt.to_period("M").astype(str)
incident_level["quarter"] = incident_level["reporteddate"].dt.to_period("Q").astype(str)
incident_level["quarter_date"] = incident_level["reporteddate"].dt.to_period("Q").dt.start_time
incident_level["post_2017_01_21"] = incident_level["reporteddate"] >= policy_date

incident_level = incident_level[
    [
        "incidentnum",
        "reporteddate",
        "month",
        "quarter",
        "quarter_date",
        "post_2017_01_21",
        "tract_geoid",
        "NAMELSAD",
        "beat",
        "eth_group",
        "victimtype_values",
        "unique_victimtype_count",
        "offense_group",
        "serious_crime",
        "severity_rank",
        "row_count",
        "unique_servnumid_count",
        "unique_offincident_count",
        "unique_involvement_count",
        "involvement_values",
        "offincident_values",
        "status_values",
        "x_coordinate",
        "y_cordinate"
    ]
]

incident_level.to_csv(incident_output, index=False)

print("Saved individual-victim tract incident-level file:")
print(incident_output)
print()

category_counts = incident_level.groupby(
    ["tract_geoid", "quarter", "quarter_date", "eth_group", "offense_group"]
).agg(
    incident_count=("incidentnum", "nunique")
).reset_index()

category_counts = category_counts.rename(columns={"offense_group": "outcome_group"})

serious_counts = incident_level[incident_level["serious_crime"] == True].groupby(
    ["tract_geoid", "quarter", "quarter_date", "eth_group"]
).agg(
    incident_count=("incidentnum", "nunique")
).reset_index()

serious_counts["outcome_group"] = "Serious"

all_counts = incident_level.groupby(
    ["tract_geoid", "quarter", "quarter_date", "eth_group"]
).agg(
    incident_count=("incidentnum", "nunique")
).reset_index()

all_counts["outcome_group"] = "All"

panel_counts = pd.concat([all_counts, serious_counts, category_counts], ignore_index=True)

tract_geoid_list = sorted(tracts_dallas["tract_geoid"].dropna().unique().tolist())
eth_groups = ["Hispanic", "Non-Hispanic"]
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
    names=["tract_geoid", "quarter", "eth_group", "outcome_group"]
).to_frame(index=False)

full_index = full_index.merge(quarter_lookup, on="quarter", how="left")

panel = full_index.merge(
    panel_counts,
    on=["tract_geoid", "quarter", "quarter_date", "eth_group", "outcome_group"],
    how="left"
)

panel["incident_count"] = panel["incident_count"].fillna(0).astype(int)
panel["log_incident_count"] = np.log1p(panel["incident_count"])
panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["post_2017_q1"] = np.where(panel["quarter_date"] >= pd.to_datetime("2017-01-01"), 1, 0)

panel = panel[
    [
        "tract_geoid",
        "quarter",
        "quarter_date",
        "eth_group",
        "hispanic",
        "outcome_group",
        "incident_count",
        "log_incident_count",
        "post_2017_q1"
    ]
]

panel.to_csv(panel_output, index=False)

sample_construction = pd.DataFrame(sample_rows)
sample_construction.to_csv(sample_output, index=False)

print("Saved individual-victim tract-quarter panel:")
print(panel_output)
print()

print("Saved sample construction counts:")
print(sample_output)
print()

print("Saved tract assignment diagnostics:")
print(tract_assignment_output)
print()

print("Mixed Hispanic/Non-Hispanic individual-victim incidentnums dropped:", len(mixed_ids))
print("Tracts in balanced panel:", len(tract_geoid_list))
print("Rows in balanced panel:", len(panel))
print("Done")