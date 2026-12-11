# This script reads the raw Dallas police incidents file and creates one Excel workbook.
# Each column gets its own sheet. Simple categorical variables get unique-value counts.
# Variables that are messy or too detailed, like dates, IDs, coordinates, addresses, names, etc., get a more detailed summary

import pandas as pd
import numpy as np
import os
import re

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")
output_folder = os.path.join(spt_root, "outputs")
raw_file = os.path.join(data_folder, "dallas_police_incidents_raw.csv")
output_file = os.path.join(output_folder, "unique_values_vars.xlsx")

os.makedirs(output_folder, exist_ok=True)

chunksize = 100000
top_n = 75

date_vars = ["date1", "date2_of_occurrence_2", "reporteddate", "edate", "callorgdate", "callreceived", "callcleared", "calldispatched", "upzdate"]
time_vars = ["time1", "time2", "etime"]
id_vars = ["incidentnum", "servnumid", "cfs_number"]
name_vars = ["ro1name", "ro2name"]
badge_vars = ["ro1badge", "ro2badge", "reptoff", "assoffbadge", "reviewbadgenum"]
address_vars = ["incident_address", "apt", "geocoded_column"]
long_text_vars = ["mo"]
coordinate_vars = ["x_coordinate", "y_cordinate"]
high_unique_vars = ["offincident", "premise", "objattack", "penalcode"]

def clean_sheet_name(name, used_names):
    name = re.sub(r"[\[\]\:\*\?\/\\]", "_", str(name)).strip()
    if name == "":
        name = "sheet"

    name = name[:31]
    base = name
    i = 1

    while name in used_names:
        suffix = "_" + str(i)
        name = base[:31 - len(suffix)] + suffix
        i += 1

    used_names.add(name)
    return name

def clean_value_series(s):
    s = s.astype("object")
    s = s.where(~s.isna(), "[MISSING]")
    s = s.astype(str).str.strip()
    s = s.replace("", "[BLANK]")
    return s

def add_counts(old_counts, new_counts):
    if old_counts is None:
        return new_counts
    return old_counts.add(new_counts, fill_value=0)

def classify_var(col):
    col_lower = col.lower()

    if col in date_vars or "date" in col_lower or col_lower in ["edate", "upzdate"]:
        return "date"

    if col in time_vars or "time" in col_lower:
        return "time"

    if col in coordinate_vars:
        return "numeric_summary"

    if col in id_vars:
        return "id_summary"

    if col in name_vars or col in badge_vars or col in address_vars or col in long_text_vars or col in high_unique_vars:
        return "top_values_summary"

    return "unique_counts"

first_chunk = pd.read_csv(raw_file, nrows=5000, low_memory=False)
all_columns = list(first_chunk.columns)

var_types = {}
counts_dict = {}
date_counts = {}
time_counts = {}
summary_rows = {}

for col in all_columns:
    var_types[col] = classify_var(col)
    counts_dict[col] = None
    date_counts[col] = {}
    time_counts[col] = {}
    summary_rows[col] = {"variable": col, "analysis_type": var_types[col], "rows": 0, "missing": 0, "nonmissing": 0, "unique_nonmissing": set()}

print("Reading raw file in chunks...")

for chunk in pd.read_csv(raw_file, chunksize=chunksize, low_memory=False):
    for col in all_columns:
        s = chunk[col]
        analysis_type = var_types[col]

        summary_rows[col]["rows"] += len(s)
        summary_rows[col]["missing"] += int(s.isna().sum())
        summary_rows[col]["nonmissing"] += int(s.notna().sum())

        nonmissing_sample = s.dropna().astype(str).str.strip()
        if len(summary_rows[col]["unique_nonmissing"]) <= 50000:
            summary_rows[col]["unique_nonmissing"].update(nonmissing_sample.unique().tolist())

        if analysis_type in ["unique_counts", "top_values_summary", "id_summary"]:
            cleaned = clean_value_series(s)
            vc = cleaned.value_counts(dropna=False)
            counts_dict[col] = add_counts(counts_dict[col], vc)

        elif analysis_type == "date":
            parsed = pd.to_datetime(s, errors="coerce")
            years = parsed.dt.year.fillna(-9999).astype(int).value_counts()
            months = parsed.dt.to_period("M").astype(str).replace("NaT", "[MISSING]").value_counts()
            weekdays = parsed.dt.day_name().fillna("[MISSING]").value_counts()

            if "years" not in date_counts[col]:
                date_counts[col]["years"] = None
                date_counts[col]["months"] = None
                date_counts[col]["weekdays"] = None
                date_counts[col]["min_date"] = None
                date_counts[col]["max_date"] = None
                date_counts[col]["unparseable_nonmissing"] = 0

            date_counts[col]["years"] = add_counts(date_counts[col]["years"], years)
            date_counts[col]["months"] = add_counts(date_counts[col]["months"], months)
            date_counts[col]["weekdays"] = add_counts(date_counts[col]["weekdays"], weekdays)
            date_counts[col]["unparseable_nonmissing"] += int(parsed.isna().sum() - s.isna().sum())

            temp_min = parsed.min()
            temp_max = parsed.max()

            if pd.notna(temp_min) and (date_counts[col]["min_date"] is None or temp_min < date_counts[col]["min_date"]):
                date_counts[col]["min_date"] = temp_min

            if pd.notna(temp_max) and (date_counts[col]["max_date"] is None or temp_max > date_counts[col]["max_date"]):
                date_counts[col]["max_date"] = temp_max

        elif analysis_type == "time":
            cleaned = clean_value_series(s)
            vc = cleaned.value_counts(dropna=False)

            if "top_times" not in time_counts[col]:
                time_counts[col]["top_times"] = None

            time_counts[col]["top_times"] = add_counts(time_counts[col]["top_times"], vc)

        elif analysis_type == "numeric_summary":
            numeric = pd.to_numeric(s, errors="coerce")

            if "values" not in date_counts[col]:
                date_counts[col]["values"] = []

            sample_vals = numeric.dropna()

            if len(sample_vals) > 0 and len(date_counts[col]["values"]) < 100000:
                date_counts[col]["values"].extend(sample_vals.sample(n=min(len(sample_vals), 5000), random_state=123).tolist())

print("Finished reading raw file")

used_sheet_names = set()

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    for col in all_columns:
        analysis_type = var_types[col]
        sheet_name = clean_sheet_name(col, used_sheet_names)
        rows = summary_rows[col]["rows"]
        missing = summary_rows[col]["missing"]
        nonmissing = summary_rows[col]["nonmissing"]
        unique_count = len(summary_rows[col]["unique_nonmissing"])

        if analysis_type == "unique_counts":
            vc = counts_dict[col].sort_values(ascending=False).reset_index()
            vc.columns = [col, "count"]
            vc["percent"] = 100 * vc["count"] / rows
            vc.to_excel(writer, sheet_name=sheet_name, index=False)

        elif analysis_type == "top_values_summary":
            summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "approx_unique_nonmissing", "note"], "value": [analysis_type, rows, missing, nonmissing, unique_count, "Too many or too detailed unique values; showing top values instead of full unique-value list."]})
            vc = counts_dict[col].sort_values(ascending=False).head(top_n).reset_index()
            vc.columns = [col, "count"]
            vc["percent"] = 100 * vc["count"] / rows
            summary.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
            vc.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + 3)

        elif analysis_type == "id_summary":
            vc = counts_dict[col].sort_values(ascending=False)
            repeated = vc[(vc.index != "[MISSING]") & (vc > 1)]
            summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "approx_unique_nonmissing", "ids_appearing_more_than_once", "rows_from_repeated_ids", "note"], "value": [analysis_type, rows, missing, nonmissing, unique_count, len(repeated), int(repeated.sum()), "ID-style variable; showing duplicate diagnostics and top repeated values instead of full unique-value list."]})
            top_repeated = repeated.head(top_n).reset_index()
            top_repeated.columns = [col, "count"]
            summary.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
            top_repeated.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + 3)

        elif analysis_type == "date":
            dc = date_counts[col]
            summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "approx_unique_nonmissing", "unparseable_nonmissing", "min_date", "max_date", "note"], "value": [analysis_type, rows, missing, nonmissing, unique_count, dc.get("unparseable_nonmissing", 0), dc.get("min_date", None), dc.get("max_date", None), "Date-style variable; showing year, month, and weekday distributions instead of raw unique dates."]})

            year_counts = dc["years"].sort_index().reset_index()
            year_counts.columns = ["year", "count"]
            year_counts["year"] = year_counts["year"].replace(-9999, "[MISSING]")
            year_counts["percent"] = 100 * year_counts["count"] / rows

            month_counts = dc["months"].sort_index().reset_index()
            month_counts.columns = ["month", "count"]
            month_counts["percent"] = 100 * month_counts["count"] / rows

            weekday_counts = dc["weekdays"].sort_values(ascending=False).reset_index()
            weekday_counts.columns = ["weekday", "count"]
            weekday_counts["percent"] = 100 * weekday_counts["count"] / rows

            summary.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
            year_counts.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + 3)
            month_counts.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + len(year_counts) + 6)
            weekday_counts.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + len(year_counts) + len(month_counts) + 9)

        elif analysis_type == "time":
            tc = time_counts[col]
            summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "approx_unique_nonmissing", "note"], "value": [analysis_type, rows, missing, nonmissing, unique_count, "Time-style variable; showing most common times instead of full unique-value list."]})
            top_times = tc["top_times"].sort_values(ascending=False).head(top_n).reset_index()
            top_times.columns = [col, "count"]
            top_times["percent"] = 100 * top_times["count"] / rows
            summary.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
            top_times.to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(summary) + 3)

        elif analysis_type == "numeric_summary":
            vals = pd.Series(date_counts[col].get("values", []), dtype="float64")

            if len(vals) > 0:
                summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "mean_sample", "std_sample", "min_sample", "p1_sample", "p5_sample", "p25_sample", "median_sample", "p75_sample", "p95_sample", "p99_sample", "max_sample", "note"], "value": [analysis_type, rows, missing, nonmissing, vals.mean(), vals.std(), vals.min(), vals.quantile(0.01), vals.quantile(0.05), vals.quantile(0.25), vals.median(), vals.quantile(0.75), vals.quantile(0.95), vals.quantile(0.99), vals.max(), "Coordinate-style variable; showing numeric summary from a sample instead of full unique-value list."]})
            else:
                summary = pd.DataFrame({"stat": ["analysis_type", "rows", "missing", "nonmissing", "note"], "value": [analysis_type, rows, missing, nonmissing, "No numeric values found."]})

            summary.to_excel(writer, sheet_name=sheet_name, index=False)

    workbook = writer.book

    for ws in workbook.worksheets:
        ws.freeze_panes = "A2"

        for col_cells in ws.columns:
            max_length = 0
            col_letter = col_cells[0].column_letter

            for cell in col_cells[:200]:
                if cell.value is not None:
                    max_length = max(max_length, len(str(cell.value)))

            ws.column_dimensions[col_letter].width = min(max(max_length + 2, 10), 45)

print("Saved Excel file:")
print(output_file)