# Downloads Dallas police arrest records in batches from the city's public open-data API.
# Saves the raw arrest CSV alongside the dataset metadata and variable dictionary.

import os
import time
import requests
import pandas as pd

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"
data_folder = os.path.join(root, "data")
output_folder = os.path.join(root, "outputs")

os.makedirs(data_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

dataset_id = "sdr7-6v3j"
domain = "www.dallasopendata.com"

raw_output = os.path.join(data_folder, "dallas_police_arrests_raw.csv")
dictionary_output = os.path.join(output_folder, "dallas_police_arrests_data_dictionary.csv")
metadata_output = os.path.join(output_folder, "dallas_police_arrests_metadata.json")

api_base = f"https://{domain}/resource/{dataset_id}.json"
metadata_url = f"https://{domain}/api/views/{dataset_id}"

chunk_size = 50000


print("STEP 1: Download metadata")

metadata_response = requests.get(metadata_url, timeout=60)
metadata_response.raise_for_status()
metadata_json = metadata_response.json()

with open(metadata_output, "w", encoding="utf-8") as f:
    f.write(metadata_response.text)

columns = metadata_json["columns"]

dictionary_rows = []
field_names = []

for col in columns:
    field_name = col.get("fieldName")
    if field_name is None:
        continue

    if field_name.startswith(":"):
        continue

    field_names.append(field_name)

    dictionary_rows.append({
        "position": col.get("position"),
        "name": col.get("name"),
        "field_name": field_name,
        "data_type": col.get("dataTypeName"),
        "description": col.get("description"),
        "id": col.get("id")
    })

dictionary = pd.DataFrame(dictionary_rows)
dictionary = dictionary.sort_values("position")
field_names = dictionary["field_name"].tolist()

dictionary.to_csv(dictionary_output, index=False)

print("Official columns:", len(field_names))
print(dictionary[["position", "name", "field_name", "data_type"]].to_string(index=False))
print()
print("Saved dictionary:")
print(dictionary_output)
print()


print("STEP 2: Get row count")

count_params = {
    "$select": "count(*)"
}

count_response = requests.get(api_base, params=count_params, timeout=60)
count_response.raise_for_status()
row_count = int(count_response.json()[0]["count"])

print("Total rows:", row_count)
print()


print("STEP 3: Download raw data using fixed column order")

if os.path.exists(raw_output):
    os.remove(raw_output)

offset = 0
first_chunk = True
total_downloaded = 0

select_clause = ",".join(field_names)

while offset < row_count:
    params = {
        "$select": select_clause,
        "$limit": chunk_size,
        "$offset": offset
    }

    print(f"Downloading rows {offset:,} to {min(offset + chunk_size, row_count):,}...")

    response = requests.get(api_base, params=params, timeout=180)
    response.raise_for_status()

    records = response.json()

    if len(records) == 0:
        print("No rows returned. Stopping.")
        break

    chunk = pd.DataFrame.from_records(records)

    for col in field_names:
        if col not in chunk.columns:
            chunk[col] = pd.NA

    chunk = chunk[field_names]

    chunk.to_csv(
        raw_output,
        index=False,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        encoding="utf-8"
    )

    first_chunk = False
    total_downloaded += len(chunk)
    offset += chunk_size

    time.sleep(0.25)

print()
print("Done.")
print("Rows downloaded:", total_downloaded)
print("Saved raw data:")
print(raw_output)
print("Saved metadata:")
print(metadata_output)
print("Saved dictionary:")
print(dictionary_output)


print()
print("STEP 4: Quick read-back check")

check = pd.read_csv(raw_output, dtype=str, nrows=5, low_memory=False)
print("Read-back successful.")
print("Columns in saved raw file:", len(check.columns))
print(check.head())