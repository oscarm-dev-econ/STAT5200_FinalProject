# This script checks whether the same incidentnum has multiple offincident values.
# This helps tell whether one police report can contain multiple offense categories.

import pandas as pd
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")

output_summary = os.path.join(output_folder, "incidentnum_multiple_offincident_summary.csv")
output_examples = os.path.join(output_folder, "incidentnum_multiple_offincident_examples.csv")
output_combos = os.path.join(output_folder, "incidentnum_offincident_combo_counts.csv")

os.makedirs(output_folder, exist_ok=True)

chunksize = 100000
usecols = ["incidentnum", "offincident", "servnumid"]

print("Using file:")
print(input_file)

first_chunk = pd.read_csv(input_file, nrows=0, low_memory=False)
raw_cols = list(first_chunk.columns)

missing_cols = [col for col in usecols if col not in raw_cols]

if len(missing_cols) > 0:
    raise ValueError("These columns were not found: " + ", ".join(missing_cols))

parts = []

for chunk in pd.read_csv(input_file, chunksize=chunksize, usecols=usecols, low_memory=False):
    chunk["incidentnum_clean"] = chunk["incidentnum"].where(~chunk["incidentnum"].isna(), "[MISSING]").astype(str).str.strip()
    chunk["offincident_clean"] = chunk["offincident"].where(~chunk["offincident"].isna(), "[MISSING]").astype(str).str.strip()
    chunk["servnumid_clean"] = chunk["servnumid"].where(~chunk["servnumid"].isna(), "[MISSING]").astype(str).str.strip()
    chunk = chunk[chunk["incidentnum_clean"] != "[MISSING]"].copy()
    parts.append(chunk[["incidentnum_clean", "offincident_clean", "servnumid_clean"]])

df = pd.concat(parts, ignore_index=True)

summary = df.groupby("incidentnum_clean").agg(row_count=("incidentnum_clean", "size"), unique_offincident_count=("offincident_clean", "nunique"), unique_servnumid_count=("servnumid_clean", "nunique")).reset_index()

multi = summary[summary["unique_offincident_count"] > 1].copy()

offincident_lists = df[df["incidentnum_clean"].isin(multi["incidentnum_clean"])].drop_duplicates(["incidentnum_clean", "offincident_clean"]).groupby("incidentnum_clean")["offincident_clean"].apply(lambda x: " | ".join(sorted(x))).reset_index(name="offincident_values")

multi = multi.merge(offincident_lists, on="incidentnum_clean", how="left")
multi = multi.sort_values(["unique_offincident_count", "row_count"], ascending=False)

multi.to_csv(output_summary, index=False)

example_ids = multi["incidentnum_clean"].head(200).tolist()
examples = df[df["incidentnum_clean"].isin(example_ids)].sort_values(["incidentnum_clean", "offincident_clean", "servnumid_clean"])
examples.to_csv(output_examples, index=False)

combo_counts = multi["offincident_values"].value_counts().reset_index()
combo_counts.columns = ["offincident_combo", "incidentnum_count"]
combo_counts.to_csv(output_combos, index=False)

total_incidentnums = summary.shape[0]
multi_incidentnums = multi.shape[0]
percent_multi = 100 * multi_incidentnums / total_incidentnums

print()
print("Total unique incidentnum values:", total_incidentnums)
print("Incidentnum values with multiple offincident values:", multi_incidentnums)
print("Percent with multiple offincident values:", round(percent_multi, 3))
print()
print("Saved summary:")
print(output_summary)
print()
print("Saved examples:")
print(output_examples)
print()
print("Saved common offincident combinations:")
print(output_combos)