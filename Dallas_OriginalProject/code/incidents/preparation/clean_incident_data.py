# Reads the full Dallas police incident dataset in chunks and retains the variables needed for analysis.
# Writes the reduced file dallas_police_incidents_clean.csv without changing the raw data.

import pandas as pd
import os

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

raw_file = os.path.join(data_folder, "dallas_police_incidents_raw.csv")
output_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")

chunksize = 100000

cols_to_keep = ["beat", "victimtype", "x_coordinate", "y_cordinate", "reporteddate", "compethnicity", "offincident", "incidentnum", "servnumid", "involvement", "status"]

first_chunk = pd.read_csv(raw_file, nrows=0, low_memory=False)
raw_cols = list(first_chunk.columns)

missing_cols = [col for col in cols_to_keep if col not in raw_cols]

if len(missing_cols) > 0:
    raise ValueError("These columns were not found in the raw file: " + ", ".join(missing_cols))

if os.path.exists(output_file):
    os.remove(output_file)

first_write = True

for chunk in pd.read_csv(raw_file, chunksize=chunksize, usecols=cols_to_keep, low_memory=False):
    chunk.to_csv(output_file, mode="w" if first_write else "a", index=False, header=first_write)
    first_write = False

print("Saved clean file")
print(output_file)