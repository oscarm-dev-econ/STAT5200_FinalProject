# Profiles each column in the raw Dallas arrest dataset, including missing and common values.
# Writes a formatted Excel workbook containing variable-level distributions and summary information.

import os
import re
from collections import Counter
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

root = r"C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls"

input_file = os.path.join(root, "data", "dallas_police_arrests_raw.csv")
output_file = os.path.join(root, "outputs", "dallas_police_arrests_unique_value_counts.xlsx")

os.makedirs(os.path.dirname(output_file), exist_ok=True)

chunk_size = 50000

top_n_for_limited_vars = 100
max_unique_values_for_full_sheet = 5000

limited_name_patterns = [
    "date",
    "time",
    "address",
    "apt",
    "incidentnum",
    "arrestnumber",
    "cfs",
    "case",
    "number",
    "name",
    "officer",
    "ofcr",
    "x_coordinate",
    "y_coordinate",
    "latitude",
    "longitude",
    "geo",
    "location"
]

max_excel_sheet_name_length = 31


def normalize_value(x):
    if pd.isna(x):
        return "[MISSING]"

    x = str(x).strip()

    if x == "":
        return "[MISSING]"

    return x


def is_limited_variable(col):
    col_lower = col.lower()

    for pattern in limited_name_patterns:
        if pattern in col_lower:
            return True

    return False


def clean_sheet_name(name, used_names):
    name = str(name)
    name = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)
    name = name.strip()

    if name == "":
        name = "sheet"

    name = name[:max_excel_sheet_name_length]

    original = name
    counter = 1

    while name in used_names:
        suffix = f"_{counter}"
        name = original[:max_excel_sheet_name_length - len(suffix)] + suffix
        counter += 1

    used_names.add(name)

    return name


print("STEP 1: Read columns")

try:
    header = pd.read_csv(input_file, dtype=str, nrows=0)
except Exception as e:
    print()
    print("Could not read the raw CSV header.")
    print("This may mean the raw download is structurally broken.")
    print("Rerun the fixed raw downloader first, then rerun this script.")
    print()
    raise e

columns = header.columns.tolist()

print("Columns found:", len(columns))
for col in columns:
    print("  ", col)

print()
print("STEP 2: Count unique values for every variable")

counters = {col: Counter() for col in columns}
missing_counts = {col: 0 for col in columns}
total_rows = 0

try:
    reader = pd.read_csv(input_file, dtype=str, chunksize=chunk_size, low_memory=False)
except Exception as e:
    print()
    print("Could not start reading the raw CSV.")
    print("This may mean the raw download is structurally broken.")
    print("Rerun the fixed raw downloader first, then rerun this script.")
    print()
    raise e

for chunk_number, chunk in enumerate(reader, start=1):
    print(f"Processing chunk {chunk_number:,}...")

    total_rows += len(chunk)

    for col in columns:
        if col not in chunk.columns:
            values = pd.Series(["[MISSING]"] * len(chunk))
        else:
            values = chunk[col].map(normalize_value)

        missing_counts[col] += int((values == "[MISSING]").sum())
        counters[col].update(values.tolist())

print()
print("Total rows processed:", total_rows)

print()
print("STEP 3: Write Excel workbook")

summary_rows = []
used_sheet_names = set()

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    for col in columns:
        counter = counters[col]
        n_unique = len(counter)
        limited_by_name = is_limited_variable(col)
        limited_by_cardinality = n_unique > max_unique_values_for_full_sheet

        if limited_by_name or limited_by_cardinality:
            values_to_write = counter.most_common(top_n_for_limited_vars)
            sheet_note = f"Top {top_n_for_limited_vars} most common values only"
            values_shown = len(values_to_write)
            full_values_shown = False
        else:
            values_to_write = counter.most_common()
            sheet_note = "All unique values shown"
            values_shown = len(values_to_write)
            full_values_shown = True

        out = pd.DataFrame(values_to_write, columns=["value", "count"])
        out.insert(0, "rank", range(1, len(out) + 1))
        out["share"] = out["count"] / total_rows

        meta = pd.DataFrame({
            "field": [
                "variable",
                "total_rows",
                "unique_values",
                "missing_or_blank",
                "values_shown",
                "note"
            ],
            "value": [
                col,
                total_rows,
                n_unique,
                missing_counts[col],
                values_shown,
                sheet_note
            ]
        })

        sheet_name = clean_sheet_name(col, used_sheet_names)

        meta.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
        out.to_excel(writer, sheet_name=sheet_name, index=False, startrow=8)

        summary_rows.append({
            "variable": col,
            "sheet_name": sheet_name,
            "total_rows": total_rows,
            "unique_values": n_unique,
            "missing_or_blank": missing_counts[col],
            "values_shown": values_shown,
            "full_values_shown": full_values_shown,
            "limited_by_name": limited_by_name,
            "limited_by_cardinality": limited_by_cardinality,
            "note": sheet_note
        })

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(["full_values_shown", "unique_values"], ascending=[True, False])

    summary.to_excel(writer, sheet_name="summary", index=False)

print("Workbook written:")
print(output_file)

print()
print("STEP 4: Format workbook")

wb = load_workbook(output_file)

for ws in wb.worksheets:
    ws.freeze_panes = "A10" if ws.title != "summary" else "A2"

    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9EAF7")
        cell.alignment = Alignment(horizontal="center")

    if ws.title != "summary":
        for cell in ws[9]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="D9EAF7")
            cell.alignment = Alignment(horizontal="center")

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)

        if col_idx == 1:
            ws.column_dimensions[col_letter].width = 16
        elif col_idx == 2:
            ws.column_dimensions[col_letter].width = 48
        else:
            ws.column_dimensions[col_letter].width = 18

    if ws.title != "summary":
        for row in ws.iter_rows(min_row=10, max_row=ws.max_row, min_col=4, max_col=4):
            for cell in row:
                cell.number_format = "0.00%"

    if ws.title == "summary":
        for col_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col_idx)
            ws.column_dimensions[col_letter].width = 22

wb.save(output_file)

print()
print("Done.")
print("Saved:")
print(output_file)