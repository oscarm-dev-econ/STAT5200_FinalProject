# Checks whether incident numbers mix Individual with other victim types, and whether rows with missing victimtype have usable compethnicity values.

import os
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

spt_root = os.path.join("c:", os.sep, "Users", "Oscar", "Dropbox", "prj_py", "dallasHispanicsCalls")
data_folder = os.path.join(spt_root, "data")

input_file = os.path.join(data_folder, "dallas_police_incidents_clean.csv")

id_col = "incidentnum"
date_col = "reporteddate"
victimtype_col = "victimtype"
eth_col = "compethnicity"

chunk_size = 250_000

use_analysis_window = False
analysis_start = pd.to_datetime("2015-10-01")
analysis_end_exclusive = pd.to_datetime("2019-01-01")

def clean_text(x):
    if pd.isna(x):
        return "[MISSING]"

    x = str(x).strip()

    if x == "":
        return "[MISSING]"

    return x

def is_nonmissing_ethnicity(x):
    x = clean_text(x)

    if x in ["[MISSING]", "Unknown", "UNKNOWN", "NA", "N/A", "NULL", "None", "NONE", "."]:
        return False

    return True

def is_valid_hisp_nonhisp_ethnicity(x):
    x = clean_text(x)

    return x in ["Hispanic or Latino", "Non-Hispanic or Latino"]

def pct(num, den):
    if den == 0:
        return np.nan

    return 100 * num / den

def fmt_int(x):
    return f"{int(x):,}"

def fmt_pct(x):
    if pd.isna(x):
        return ""
    return f"{x:.2f}"

available_cols = pd.read_csv(input_file, nrows=0).columns.tolist()

cols_to_use = [id_col, victimtype_col, eth_col]

if use_analysis_window:
    cols_to_use.append(date_col)

missing_cols = [c for c in cols_to_use if c not in available_cols]

if len(missing_cols) > 0:
    raise ValueError("Missing required columns: " + ", ".join(missing_cols))

total_rows = 0
kept_rows = 0

victimtype_stats = defaultdict(lambda: {
    "rows": 0,
    "nonmissing_compethnicity_rows": 0,
    "valid_hisp_nonhisp_compethnicity_rows": 0,
    "missing_compethnicity_rows": 0
})

missing_victimtype_eth_values = Counter()

incident_victimtypes = defaultdict(set)
incident_missing_victimtype_eth_values = defaultdict(set)

incident_has_missing_victimtype = defaultdict(bool)
incident_has_individual = defaultdict(bool)
incident_has_explicit_nonindividual = defaultdict(bool)

incident_has_nonmissing_eth_on_missing_victimtype_row = defaultdict(bool)
incident_has_valid_eth_on_missing_victimtype_row = defaultdict(bool)

incident_has_nonmissing_eth_on_individual_row = defaultdict(bool)
incident_has_valid_eth_on_individual_row = defaultdict(bool)

incident_row_counts = Counter()

for chunk in pd.read_csv(input_file, usecols=cols_to_use, chunksize=chunk_size, low_memory=False):
    total_rows += len(chunk)

    chunk[id_col + "_clean"] = chunk[id_col].apply(clean_text)
    chunk = chunk[chunk[id_col + "_clean"] != "[MISSING]"].copy()

    if use_analysis_window:
        chunk[date_col] = pd.to_datetime(chunk[date_col], errors="coerce")
        chunk = chunk[
            chunk[date_col].notna()
            & (chunk[date_col] >= analysis_start)
            & (chunk[date_col] < analysis_end_exclusive)
        ].copy()

    if len(chunk) == 0:
        continue

    kept_rows += len(chunk)

    chunk["victimtype_clean"] = chunk[victimtype_col].apply(clean_text)
    chunk["compethnicity_clean"] = chunk[eth_col].apply(clean_text)

    chunk["compethnicity_nonmissing"] = chunk["compethnicity_clean"].apply(is_nonmissing_ethnicity)
    chunk["compethnicity_valid_hisp_nonhisp"] = chunk["compethnicity_clean"].apply(is_valid_hisp_nonhisp_ethnicity)

    vt_grouped = (
        chunk.groupby("victimtype_clean")
        .agg(
            rows=(id_col + "_clean", "size"),
            nonmissing_compethnicity_rows=("compethnicity_nonmissing", "sum"),
            valid_hisp_nonhisp_compethnicity_rows=("compethnicity_valid_hisp_nonhisp", "sum")
        )
        .reset_index()
    )

    for _, row in vt_grouped.iterrows():
        vt = row["victimtype_clean"]
        rows = int(row["rows"])
        nonmissing_eth = int(row["nonmissing_compethnicity_rows"])
        valid_eth = int(row["valid_hisp_nonhisp_compethnicity_rows"])

        victimtype_stats[vt]["rows"] += rows
        victimtype_stats[vt]["nonmissing_compethnicity_rows"] += nonmissing_eth
        victimtype_stats[vt]["valid_hisp_nonhisp_compethnicity_rows"] += valid_eth
        victimtype_stats[vt]["missing_compethnicity_rows"] += rows - nonmissing_eth

    missing_vt_rows = chunk[chunk["victimtype_clean"] == "[MISSING]"].copy()

    if len(missing_vt_rows) > 0:
        missing_victimtype_eth_values.update(missing_vt_rows["compethnicity_clean"].tolist())

    for inc, sub in chunk.groupby(id_col + "_clean", sort=False):
        incident_row_counts[inc] += len(sub)

        vt_values = set(sub["victimtype_clean"].dropna().astype(str).str.strip())
        eth_missing_vt_values = set(
            sub.loc[sub["victimtype_clean"] == "[MISSING]", "compethnicity_clean"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        incident_victimtypes[inc].update(vt_values)
        incident_missing_victimtype_eth_values[inc].update(eth_missing_vt_values)

        if "Individual" in vt_values:
            incident_has_individual[inc] = True

        if "[MISSING]" in vt_values:
            incident_has_missing_victimtype[inc] = True

        explicit_nonindividual_values = {
            v for v in vt_values
            if v not in ["Individual", "[MISSING]"]
        }

        if len(explicit_nonindividual_values) > 0:
            incident_has_explicit_nonindividual[inc] = True

        sub_missing_vt = sub[sub["victimtype_clean"] == "[MISSING]"]

        if len(sub_missing_vt) > 0:
            if sub_missing_vt["compethnicity_nonmissing"].any():
                incident_has_nonmissing_eth_on_missing_victimtype_row[inc] = True

            if sub_missing_vt["compethnicity_valid_hisp_nonhisp"].any():
                incident_has_valid_eth_on_missing_victimtype_row[inc] = True

        sub_individual = sub[sub["victimtype_clean"] == "Individual"]

        if len(sub_individual) > 0:
            if sub_individual["compethnicity_nonmissing"].any():
                incident_has_nonmissing_eth_on_individual_row[inc] = True

            if sub_individual["compethnicity_valid_hisp_nonhisp"].any():
                incident_has_valid_eth_on_individual_row[inc] = True

victimtype_summary_rows = []

for vt, stats in victimtype_stats.items():
    rows = stats["rows"]
    nonmissing_eth = stats["nonmissing_compethnicity_rows"]
    valid_eth = stats["valid_hisp_nonhisp_compethnicity_rows"]
    missing_eth = stats["missing_compethnicity_rows"]

    victimtype_summary_rows.append({
        "victimtype": vt,
        "rows": rows,
        "row_percent": pct(rows, kept_rows),
        "missing_compethnicity_rows": missing_eth,
        "missing_compethnicity_percent": pct(missing_eth, rows),
        "nonmissing_compethnicity_rows": nonmissing_eth,
        "nonmissing_compethnicity_percent": pct(nonmissing_eth, rows),
        "valid_hisp_nonhisp_compethnicity_rows": valid_eth,
        "valid_hisp_nonhisp_compethnicity_percent": pct(valid_eth, rows)
    })

victimtype_summary = pd.DataFrame(victimtype_summary_rows)
victimtype_summary = victimtype_summary.sort_values("rows", ascending=False)

print("=" * 100)
print("ROW-LEVEL VICTIMTYPE × COMPETHNICITY SUMMARY")
print("=" * 100)

print(victimtype_summary.to_string(index=False, formatters={
    "rows": fmt_int,
    "row_percent": fmt_pct,
    "missing_compethnicity_rows": fmt_int,
    "missing_compethnicity_percent": fmt_pct,
    "nonmissing_compethnicity_rows": fmt_int,
    "nonmissing_compethnicity_percent": fmt_pct,
    "valid_hisp_nonhisp_compethnicity_rows": fmt_int,
    "valid_hisp_nonhisp_compethnicity_percent": fmt_pct
}))

total_incidents = len(incident_victimtypes)

incident_category_counts = Counter()
victimtype_combo_counts = Counter()

individual_plus_explicit_nonindividual = []
individual_plus_missing = []
individual_plus_explicit_nonindividual_plus_missing = []
missing_victimtype_only = []
missing_victimtype_with_valid_eth = []
missing_victimtype_with_nonmissing_eth = []
missing_victimtype_with_valid_eth_and_no_individual = []
missing_victimtype_with_valid_eth_and_also_individual = []

for inc, vt_values in incident_victimtypes.items():
    has_individual = incident_has_individual[inc]
    has_missing = incident_has_missing_victimtype[inc]
    has_explicit_nonindividual = incident_has_explicit_nonindividual[inc]

    combo = " | ".join(sorted(vt_values))
    victimtype_combo_counts[combo] += 1

    if has_individual and has_explicit_nonindividual and has_missing:
        incident_category_counts["Individual + explicit non-individual + [MISSING]"] += 1
        individual_plus_explicit_nonindividual_plus_missing.append(inc)

    elif has_individual and has_explicit_nonindividual:
        incident_category_counts["Individual + explicit non-individual"] += 1
        individual_plus_explicit_nonindividual.append(inc)

    elif has_individual and has_missing:
        incident_category_counts["Individual + [MISSING]"] += 1
        individual_plus_missing.append(inc)

    elif has_individual:
        incident_category_counts["Individual only"] += 1

    elif has_explicit_nonindividual and has_missing:
        incident_category_counts["Explicit non-individual + [MISSING]"] += 1

    elif has_explicit_nonindividual:
        incident_category_counts["Explicit non-individual only"] += 1

    elif has_missing:
        incident_category_counts["[MISSING] only"] += 1
        missing_victimtype_only.append(inc)

    else:
        incident_category_counts["Other / unexpected"] += 1

    if has_missing:
        if incident_has_nonmissing_eth_on_missing_victimtype_row[inc]:
            missing_victimtype_with_nonmissing_eth.append(inc)

        if incident_has_valid_eth_on_missing_victimtype_row[inc]:
            missing_victimtype_with_valid_eth.append(inc)

            if has_individual:
                missing_victimtype_with_valid_eth_and_also_individual.append(inc)
            else:
                missing_victimtype_with_valid_eth_and_no_individual.append(inc)

incident_summary = pd.DataFrame([
    {
        "incident_victimtype_pattern": k,
        "unique_incidentnums": v,
        "percent_of_incidents": pct(v, total_incidents)
    }
    for k, v in incident_category_counts.items()
]).sort_values("unique_incidentnums", ascending=False)

print()
print("=" * 100)
print("INCIDENT-LEVEL VICTIMTYPE PATTERNS")
print("=" * 100)

print("Total unique incidentnums checked:", f"{total_incidents:,}")
print()
print(incident_summary.to_string(index=False, formatters={
    "unique_incidentnums": fmt_int,
    "percent_of_incidents": fmt_pct
}))

combo_summary = pd.DataFrame([
    {
        "victimtype_combination_within_incidentnum": k,
        "unique_incidentnums": v,
        "percent_of_incidents": pct(v, total_incidents)
    }
    for k, v in victimtype_combo_counts.items()
]).sort_values("unique_incidentnums", ascending=False)

print()
print("=" * 100)
print("TOP VICTIMTYPE COMBINATIONS WITHIN INCIDENTNUM")
print("=" * 100)

print(combo_summary.head(30).to_string(index=False, formatters={
    "unique_incidentnums": fmt_int,
    "percent_of_incidents": fmt_pct
}))

missing_vt_rows_total = victimtype_stats["[MISSING]"]["rows"]
missing_vt_rows_with_nonmissing_eth = victimtype_stats["[MISSING]"]["nonmissing_compethnicity_rows"]
missing_vt_rows_with_valid_eth = victimtype_stats["[MISSING]"]["valid_hisp_nonhisp_compethnicity_rows"]

missing_vt_incidents_total = sum(1 for inc in incident_victimtypes if incident_has_missing_victimtype[inc])

print()
print("=" * 100)
print("[MISSING] VICTIMTYPE ROWS: DO THEY HAVE COMPETHNICITY?")
print("=" * 100)

print("Rows with victimtype == [MISSING]:", f"{missing_vt_rows_total:,}")
print("Rows with victimtype == [MISSING] and non-missing compethnicity:", f"{missing_vt_rows_with_nonmissing_eth:,}")
print("Percent:", fmt_pct(pct(missing_vt_rows_with_nonmissing_eth, missing_vt_rows_total)))
print()
print("Rows with victimtype == [MISSING] and valid Hispanic/Non-Hispanic compethnicity:", f"{missing_vt_rows_with_valid_eth:,}")
print("Percent:", fmt_pct(pct(missing_vt_rows_with_valid_eth, missing_vt_rows_total)))

print()
print("Unique incidentnums with at least one [MISSING] victimtype row:", f"{missing_vt_incidents_total:,}")
print("Unique incidentnums with [MISSING] victimtype row and non-missing compethnicity on that row:", f"{len(missing_victimtype_with_nonmissing_eth):,}")
print("Percent:", fmt_pct(pct(len(missing_victimtype_with_nonmissing_eth), missing_vt_incidents_total)))
print()
print("Unique incidentnums with [MISSING] victimtype row and valid Hispanic/Non-Hispanic compethnicity on that row:", f"{len(missing_victimtype_with_valid_eth):,}")
print("Percent:", fmt_pct(pct(len(missing_victimtype_with_valid_eth), missing_vt_incidents_total)))

print()
print("Of the [MISSING] victimtype incidents with valid ethnicity:")
print("Also have an Individual row somewhere in same incidentnum:", f"{len(missing_victimtype_with_valid_eth_and_also_individual):,}")
print("Do NOT have an Individual row in same incidentnum:", f"{len(missing_victimtype_with_valid_eth_and_no_individual):,}")

missing_vt_eth_summary = pd.DataFrame([
    {
        "compethnicity_value_on_missing_victimtype_rows": k,
        "rows": v,
        "percent": pct(v, missing_vt_rows_total)
    }
    for k, v in missing_victimtype_eth_values.items()
]).sort_values("rows", ascending=False)

print()
print("=" * 100)
print("COMPETHNICITY VALUES AMONG ROWS WITH VICTIMTYPE == [MISSING]")
print("=" * 100)

print(missing_vt_eth_summary.to_string(index=False, formatters={
    "rows": fmt_int,
    "percent": fmt_pct
}))

n_ind_plus_nonind = len(individual_plus_explicit_nonindividual)
n_ind_plus_missing = len(individual_plus_missing)
n_ind_plus_nonind_plus_missing = len(individual_plus_explicit_nonindividual_plus_missing)

print()
print("=" * 100)
print("DIRECT CHECK: DOES ONE INCIDENTNUM EVER MIX INDIVIDUAL WITH OTHER VICTIM TYPES?")
print("=" * 100)

print("Individual + explicit non-individual incidentnums:", f"{n_ind_plus_nonind:,}")
print("Percent of all incidentnums:", fmt_pct(pct(n_ind_plus_nonind, total_incidents)))
print()
print("Individual + [MISSING] incidentnums:", f"{n_ind_plus_missing:,}")
print("Percent of all incidentnums:", fmt_pct(pct(n_ind_plus_missing, total_incidents)))
print()
print("Individual + explicit non-individual + [MISSING] incidentnums:", f"{n_ind_plus_nonind_plus_missing:,}")
print("Percent of all incidentnums:", fmt_pct(pct(n_ind_plus_nonind_plus_missing, total_incidents)))

print()
print("Example incidentnums with Individual + explicit non-individual:")
print(individual_plus_explicit_nonindividual[:25])

print()
print("Example incidentnums with Individual + [MISSING]:")
print(individual_plus_missing[:25])

print()
print("=" * 100)
print("DONE")
print("=" * 100)