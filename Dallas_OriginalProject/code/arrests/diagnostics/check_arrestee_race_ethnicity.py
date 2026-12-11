# Cross-tabulates the race and ethnicity fields in Dallas arrest records.
# Identifies potentially inconsistent Hispanic classifications and saves the distributions to Excel.

import os
import pandas as pd

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"

input_file = os.path.join(root, "data", "dallas_police_arrests_raw.csv")
output_file = os.path.join(root, "outputs", "dallas_police_arrests_race_ethnic_crosstab.xlsx")

df = pd.read_csv(input_file, dtype=str, low_memory=False)

for col in ["race", "ethnic"]:
    df[col] = df[col].fillna("[MISSING]").astype(str).str.strip()
    df.loc[df[col] == "", col] = "[MISSING]"

crosstab = pd.crosstab(df["race"], df["ethnic"], margins=True)

long = (
    df.groupby(["race", "ethnic"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

long["share_of_all"] = long["count"] / len(df)

race_totals = (
    df.groupby("race")
    .size()
    .reset_index(name="race_total")
)

ethnic_totals = (
    df.groupby("ethnic")
    .size()
    .reset_index(name="ethnic_total")
)

hispanic_any = df[
    (df["race"].str.lower() == "hispanic or latino") |
    (df["ethnic"].str.lower() == "hispanic or latino")
].copy()

hispanic_any_counts = (
    hispanic_any.groupby(["race", "ethnic"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print("Rows:", len(df))
print()
print("Race totals:")
print(race_totals.sort_values("race_total", ascending=False).to_string(index=False))
print()
print("Ethnic totals:")
print(ethnic_totals.sort_values("ethnic_total", ascending=False).to_string(index=False))
print()
print("Race x ethnic combinations involving Hispanic:")
print(hispanic_any_counts.to_string(index=False))

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    crosstab.to_excel(writer, sheet_name="race_x_ethnic")
    long.to_excel(writer, sheet_name="long_counts", index=False)
    race_totals.to_excel(writer, sheet_name="race_totals", index=False)
    ethnic_totals.to_excel(writer, sheet_name="ethnic_totals", index=False)
    hispanic_any_counts.to_excel(writer, sheet_name="hispanic_any", index=False)

print()
print("Saved:")
print(output_file)