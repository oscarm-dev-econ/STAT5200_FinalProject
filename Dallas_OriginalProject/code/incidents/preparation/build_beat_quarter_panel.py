# Cleans and classifies police incidents, removes mixed-ethnicity cases, and keeps one record per incident number.
# Builds a balanced beat-by-quarter-by-ethnicity panel of reported incidents by offense category.
# Saves the incident-level file, beat-quarter panel, and sample-construction counts.

import pandas as pd
import numpy as np
import os
import runpy

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")
classification_file = os.path.join(data_folder, "offincident_classification.py")

incident_output = os.path.join(data_folder, "dallas_police_incidents_incident_level.csv")
panel_output = os.path.join(data_folder, "dallas_police_incidents_beat_quarter_panel.csv")
sample_output = os.path.join(output_folder, "sample_construction_counts.csv")

os.makedirs(output_folder, exist_ok=True)

# analysis_start = pd.to_datetime("2015-07-02") # 2014-07-01
# analysis_end = pd.to_datetime("2019-12-31")
# policy_date = pd.to_datetime("2017-01-25")

analysis_start = pd.to_datetime("2015-10-01")
analysis_end = pd.to_datetime("2018-12-31")
policy_date = pd.to_datetime("2017-02-20") 

cols_to_use = ["beat", "x_coordinate", "y_cordinate", "reporteddate", "compethnicity", "offincident", "incidentnum", "servnumid", "involvement", "status"]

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

severity_order = {"Violent": 1, "Property": 2, "Low-level": 3, "Non-criminal": 4, "All other": 5, "Unclassified": 6}
severity_names = {1: "Violent", 2: "Property", 3: "Low-level", 4: "Non-criminal", 5: "All other", 6: "Unclassified"}

print("Reading clean file...")
df = pd.read_csv(input_file, usecols=cols_to_use, low_memory=False)

sample_rows = []
sample_rows.append({"step": "Raw rows in clean file", "rows": len(df), "unique_incidentnum": df["incidentnum"].nunique()})

df["incidentnum_clean"] = df["incidentnum"].apply(clean_text)
df = df[df["incidentnum_clean"] != "[MISSING]"].copy()
sample_rows.append({"step": "Rows with non-missing incidentnum", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df["reporteddate"] = pd.to_datetime(df["reporteddate"], errors="coerce")
df = df[df["reporteddate"].notna()].copy()
sample_rows.append({"step": "Rows with usable reporteddate", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df = df[(df["reporteddate"] >= analysis_start) & (df["reporteddate"] <= analysis_end)].copy()
sample_rows.append({"step": "Rows in analysis window", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df["beat_clean"] = df["beat"].apply(clean_text)
df = df[df["beat_clean"] != "[MISSING]"].copy()
sample_rows.append({"step": "Rows with non-missing beat", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df["involvement_clean"] = df["involvement"].apply(clean_text)
# df = df[df["involvement_clean"] != "[MISSING]"].copy()
sample_rows.append({"step": "Rows with non-missing involvement", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df["eth_group"] = df["compethnicity"].apply(make_eth_group)
df = df[df["eth_group"].isin(["Hispanic", "Non-Hispanic"])].copy()
sample_rows.append({"step": "Rows with Hispanic or Non-Hispanic compethnicity", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

eth_counts = df.groupby("incidentnum_clean")["eth_group"].nunique().reset_index(name="unique_eth_group_count")
mixed_ids = set(eth_counts[eth_counts["unique_eth_group_count"] > 1]["incidentnum_clean"])

df = df[~df["incidentnum_clean"].isin(mixed_ids)].copy()
sample_rows.append({"step": "Rows after dropping mixed Hispanic/Non-Hispanic incidentnums", "rows": len(df), "unique_incidentnum": df["incidentnum_clean"].nunique()})

df["offincident_clean"] = df["offincident"].apply(clean_offincident)
df["offense_group_row"] = df["offincident_clean"].apply(classify_offincident)
df["severity_rank"] = df["offense_group_row"].map(severity_order)
df["servnumid_clean"] = df["servnumid"].apply(clean_text)
df["status_clean"] = df["status"].apply(clean_text)
df["x_coordinate"] = pd.to_numeric(df["x_coordinate"], errors="coerce")
df["y_cordinate"] = pd.to_numeric(df["y_cordinate"], errors="coerce")

incident_level = df.groupby("incidentnum_clean").agg(reporteddate=("reporteddate", "min"), beat=("beat_clean", mode_or_missing), eth_group=("eth_group", mode_or_missing), severity_rank=("severity_rank", "min"), row_count=("incidentnum_clean", "size"), unique_servnumid_count=("servnumid_clean", "nunique"), unique_offincident_count=("offincident_clean", "nunique"), unique_involvement_count=("involvement_clean", "nunique"), involvement_values=("involvement_clean", join_unique_values), offincident_values=("offincident_clean", join_unique_values), status_values=("status_clean", join_unique_values), x_coordinate=("x_coordinate", "median"), y_cordinate=("y_cordinate", "median")).reset_index()

incident_level = incident_level.rename(columns={"incidentnum_clean": "incidentnum"})
incident_level["offense_group"] = incident_level["severity_rank"].map(severity_names)
incident_level["serious_crime"] = incident_level["offense_group"].isin(["Violent", "Property"])
incident_level["month"] = incident_level["reporteddate"].dt.to_period("M").astype(str)
incident_level["quarter"] = incident_level["reporteddate"].dt.to_period("Q").astype(str)
incident_level["quarter_date"] = incident_level["reporteddate"].dt.to_period("Q").dt.start_time
incident_level["post_2017_01_21"] = incident_level["reporteddate"] >= policy_date

incident_level = incident_level[["incidentnum", "reporteddate", "month", "quarter", "quarter_date", "post_2017_01_21", "beat", "eth_group", "offense_group", "serious_crime", "severity_rank", "row_count", "unique_servnumid_count", "unique_offincident_count", "unique_involvement_count", "involvement_values", "offincident_values", "status_values", "x_coordinate", "y_cordinate"]]

sample_rows.append({"step": "Final one-row-per-incidentnum file", "rows": len(incident_level), "unique_incidentnum": incident_level["incidentnum"].nunique()})

incident_level.to_csv(incident_output, index=False)

print("Saved incident-level file:")
print(incident_output)

category_counts = incident_level.groupby(["beat", "quarter", "quarter_date", "eth_group", "offense_group"]).agg(incident_count=("incidentnum", "nunique")).reset_index()
category_counts = category_counts.rename(columns={"offense_group": "outcome_group"})

serious_counts = incident_level[incident_level["serious_crime"] == True].groupby(["beat", "quarter", "quarter_date", "eth_group"]).agg(incident_count=("incidentnum", "nunique")).reset_index()
serious_counts["outcome_group"] = "Serious"

all_counts = incident_level.groupby(["beat", "quarter", "quarter_date", "eth_group"]).agg(incident_count=("incidentnum", "nunique")).reset_index()
all_counts["outcome_group"] = "All"

panel_counts = pd.concat([all_counts, serious_counts, category_counts], ignore_index=True)

beats = sorted(incident_level["beat"].dropna().unique().tolist())
eth_groups = ["Hispanic", "Non-Hispanic"]
outcome_groups = ["All", "Serious", "Violent", "Property", "Low-level", "Non-criminal", "All other", "Unclassified"]

quarters = pd.period_range(start=analysis_start.to_period("Q"), end=analysis_end.to_period("Q"), freq="Q")
quarter_lookup = pd.DataFrame({"quarter": quarters.astype(str), "quarter_date": quarters.to_timestamp()})

full_index = pd.MultiIndex.from_product([beats, quarter_lookup["quarter"].tolist(), eth_groups, outcome_groups], names=["beat", "quarter", "eth_group", "outcome_group"]).to_frame(index=False)
full_index = full_index.merge(quarter_lookup, on="quarter", how="left")

panel = full_index.merge(panel_counts, on=["beat", "quarter", "quarter_date", "eth_group", "outcome_group"], how="left")
panel["incident_count"] = panel["incident_count"].fillna(0).astype(int)
panel["log_incident_count"] = np.log1p(panel["incident_count"])
panel["hispanic"] = np.where(panel["eth_group"] == "Hispanic", 1, 0)
panel["post_2017_q1"] = np.where(panel["quarter_date"] >= pd.to_datetime("2017-01-01"), 1, 0)

panel = panel[["beat", "quarter", "quarter_date", "eth_group", "hispanic", "outcome_group", "incident_count", "log_incident_count", "post_2017_q1"]]
panel.to_csv(panel_output, index=False)

sample_construction = pd.DataFrame(sample_rows)
sample_construction.to_csv(sample_output, index=False)

print("Saved beat-quarter panel")
print(panel_output)
print()
print("Saved sample construction counts")
print(sample_output)
print()
print("Mixed Hispanic/Non-Hispanic incidentnums dropped:", len(mixed_ids))
print("Done")
