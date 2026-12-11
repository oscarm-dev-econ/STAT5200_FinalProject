# Retrieves official Dallas police-beat codes from the city's GIS service.
# Compares those codes with beats found in the incident data to identify unmatched or inconsistent codes.

import os
import requests
import pandas as pd
from collections import defaultdict

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")

id_col = "incidentnum"
beat_col = "beat"

chunksize = 250_000

url = "https://gis.dallascityhall.com/arcgis/rest/services/Crm_public/CrmLayers/MapServer/14/query"

params = {
    "where": "1=1",
    "outFields": "BEAT,SECTOR,DIVISION",
    "returnGeometry": "false",
    "f": "json",
    "orderByFields": "BEAT"
}

def clean_beat(x):
    if pd.isna(x):
        return None

    x = str(x).strip().upper()

    if x in ["", "NAN", "NONE", "NULL", "NA", "N/A", ".", "[MISSING]"]:
        return None

    if x.endswith(".0"):
        x = x[:-2]

    return x

print("=" * 100)
print("READING OFFICIAL DPD GIS BEATS")
print("=" * 100)

response = requests.get(url, params=params)
response.raise_for_status()

data = response.json()

if "features" not in data:
    print(data)
    raise ValueError("GIS response did not contain features.")

official_rows = [feature["attributes"] for feature in data["features"]]
official_beats = pd.DataFrame(official_rows)

official_beats["beat_clean"] = official_beats["BEAT"].apply(clean_beat)

official_beats = official_beats[
    official_beats["beat_clean"].notna()
].drop_duplicates().copy()

official_beat_set = set(official_beats["beat_clean"])

print("Official GIS beat rows:", f"{len(official_beats):,}")
print("Official unique GIS beats:", f"{len(official_beat_set):,}")
print()

print("=" * 100)
print("READING DATASET BEATS")
print("=" * 100)

dataset_beat_row_counts = defaultdict(int)
dataset_beat_incidentnums = defaultdict(set)
raw_values_by_clean_beat = defaultdict(set)

total_rows = 0
rows_with_valid_beat = 0

for chunk in pd.read_csv(
    input_file,
    usecols=[id_col, beat_col],
    chunksize=chunksize,
    low_memory=False
):
    total_rows += len(chunk)

    chunk[id_col] = chunk[id_col].astype(str).str.strip()
    chunk[beat_col + "_raw"] = chunk[beat_col]
    chunk["beat_clean"] = chunk[beat_col].apply(clean_beat)

    chunk = chunk[
        chunk["beat_clean"].notna()
        & chunk[id_col].notna()
        & (chunk[id_col] != "")
        & (chunk[id_col].str.upper() != "NAN")
    ].copy()

    rows_with_valid_beat += len(chunk)

    for beat, sub in chunk.groupby("beat_clean"):
        dataset_beat_row_counts[beat] += len(sub)
        dataset_beat_incidentnums[beat].update(sub[id_col].tolist())
        raw_values_by_clean_beat[beat].update(sub[beat_col + "_raw"].astype(str).dropna().unique().tolist())

dataset_beat_set = set(dataset_beat_row_counts.keys())

print("Dataset rows:", f"{total_rows:,}")
print("Dataset rows with valid beat:", f"{rows_with_valid_beat:,}")
print("Dataset unique beats:", f"{len(dataset_beat_set):,}")
print()

beats_in_dataset_not_gis = sorted(dataset_beat_set - official_beat_set)
beats_in_gis_not_dataset = sorted(official_beat_set - dataset_beat_set)

print("=" * 100)
print("BEATS IN DATASET BUT NOT IN OFFICIAL GIS LAYER")
print("=" * 100)
print("Count:", f"{len(beats_in_dataset_not_gis):,}")
print()

if len(beats_in_dataset_not_gis) == 0:
    print("None.")
else:
    rows = []

    for beat in beats_in_dataset_not_gis:
        rows.append({
            "beat_clean": beat,
            "raw_values_seen": ", ".join(sorted(raw_values_by_clean_beat[beat])),
            "row_count": dataset_beat_row_counts[beat],
            "unique_incidentnums": len(dataset_beat_incidentnums[beat])
        })

    missing_df = pd.DataFrame(rows)
    missing_df = missing_df.sort_values(["unique_incidentnums", "row_count"], ascending=False)

    print(missing_df.to_string(index=False))

print()
print("=" * 100)
print("BEATS IN OFFICIAL GIS LAYER BUT NOT IN DATASET")
print("=" * 100)
print("Count:", f"{len(beats_in_gis_not_dataset):,}")
print()

if len(beats_in_gis_not_dataset) == 0:
    print("None.")
else:
    official_missing = official_beats[
        official_beats["beat_clean"].isin(beats_in_gis_not_dataset)
    ].copy()

    official_missing = official_missing.sort_values(["DIVISION", "SECTOR", "BEAT"])

    print(official_missing[["BEAT", "SECTOR", "DIVISION"]].to_string(index=False))

print()
print("=" * 100)
print("OFFICIAL GIS BEATS")
print("=" * 100)
print(
    official_beats
    .sort_values(["DIVISION", "SECTOR", "BEAT"])
    [["BEAT", "SECTOR", "DIVISION", "beat_clean"]]
    .to_string(index=False)
)

print()
print("Done.")
