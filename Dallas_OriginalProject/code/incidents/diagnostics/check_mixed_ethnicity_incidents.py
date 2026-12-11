# This script checks whether the same incidentnum has both Hispanic and non-Hispanic compethnicity values.
# It helps diagnose whether one police report can appear under both ethnicity groups.

import pandas as pd
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")
output_summary = os.path.join(output_folder, "incidentnum_ethnicity_mixing_summary.csv")
output_examples = os.path.join(output_folder, "incidentnum_ethnicity_mixing_examples.csv")

os.makedirs(output_folder, exist_ok=True)

chunksize = 100000
usecols = ["incidentnum", "compethnicity", "offincident", "servnumid"]

def clean_ethnicity(x):
    if pd.isna(x):
        return "Missing"

    x = str(x).strip()

    if x == "Hispanic or Latino":
        return "Hispanic"

    if x == "Non-Hispanic or Latino":
        return "Non-Hispanic"

    if x == "":
        return "Missing"

    return "Other/Unknown"

parts = []

for chunk in pd.read_csv(input_file, chunksize=chunksize, usecols=usecols, low_memory=False):
    chunk["incidentnum_clean"] = chunk["incidentnum"].where(~chunk["incidentnum"].isna(), "[MISSING]").astype(str).str.strip()
    chunk["compethnicity_clean"] = chunk["compethnicity"].apply(clean_ethnicity)
    chunk["offincident_clean"] = chunk["offincident"].where(~chunk["offincident"].isna(), "[MISSING]").astype(str).str.strip()
    chunk["servnumid_clean"] = chunk["servnumid"].where(~chunk["servnumid"].isna(), "[MISSING]").astype(str).str.strip()
    chunk = chunk[chunk["incidentnum_clean"] != "[MISSING]"].copy()
    parts.append(chunk[["incidentnum_clean", "compethnicity_clean", "offincident_clean", "servnumid_clean"]])

df = pd.concat(parts, ignore_index=True)

incident_eth = df.groupby("incidentnum_clean").agg(row_count=("incidentnum_clean", "size"), unique_ethnicity_count=("compethnicity_clean", "nunique"), has_hispanic=("compethnicity_clean", lambda x: (x == "Hispanic").any()), has_nonhispanic=("compethnicity_clean", lambda x: (x == "Non-Hispanic").any()), has_missing=("compethnicity_clean", lambda x: (x == "Missing").any()), has_other_unknown=("compethnicity_clean", lambda x: (x == "Other/Unknown").any()), unique_offincident_count=("offincident_clean", "nunique"), unique_servnumid_count=("servnumid_clean", "nunique")).reset_index()

incident_eth["mixed_hispanic_nonhispanic"] = incident_eth["has_hispanic"] & incident_eth["has_nonhispanic"]

mixed_ids = incident_eth[incident_eth["mixed_hispanic_nonhispanic"] == True]["incidentnum_clean"]

summary = pd.DataFrame({
    "stat": ["unique_incidentnum_values", "incidentnums_with_both_hispanic_and_nonhispanic", "percent_mixed_hispanic_nonhispanic", "incidentnums_hispanic_only", "incidentnums_nonhispanic_only", "incidentnums_with_hispanic_and_missing_but_no_nonhispanic", "incidentnums_with_nonhispanic_and_missing_but_no_hispanic", "incidentnums_missing_or_unknown_only"],
    "value": [
        incident_eth.shape[0],
        len(mixed_ids),
        100 * len(mixed_ids) / incident_eth.shape[0],
        ((incident_eth["has_hispanic"] == True) & (incident_eth["has_nonhispanic"] == False)).sum(),
        ((incident_eth["has_hispanic"] == False) & (incident_eth["has_nonhispanic"] == True)).sum(),
        ((incident_eth["has_hispanic"] == True) & (incident_eth["has_nonhispanic"] == False) & (incident_eth["has_missing"] == True)).sum(),
        ((incident_eth["has_hispanic"] == False) & (incident_eth["has_nonhispanic"] == True) & (incident_eth["has_missing"] == True)).sum(),
        ((incident_eth["has_hispanic"] == False) & (incident_eth["has_nonhispanic"] == False)).sum()
    ]
})

examples = df[df["incidentnum_clean"].isin(mixed_ids)].sort_values(["incidentnum_clean", "compethnicity_clean", "offincident_clean", "servnumid_clean"])

summary.to_csv(output_summary, index=False)
examples.to_csv(output_examples, index=False)

print()
print("Unique incidentnum values:", incident_eth.shape[0])
print("Incidentnum values with both Hispanic and Non-Hispanic rows:", len(mixed_ids))
print("Percent mixed:", round(100 * len(mixed_ids) / incident_eth.shape[0], 4))
print()
print("Saved summary")
print(output_summary)
print()
print("Saved examples")
print(output_examples)
