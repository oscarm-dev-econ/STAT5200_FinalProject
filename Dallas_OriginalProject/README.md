# Dallas Immigration Enforcement and Crime Reporting

Python replication code for the Dallas police incident-reporting analysis, with police-beat and census-tract specifications and an additional arrests extension.

This README gives the **download, installation, and execution order** needed to regenerate the available manuscript's tables and figures. It follows the 25-page version of the Dallas manuscript with **Table 1, Figure A1, Table 2, and Figures A2–A13**. Additional robustness and arrests scripts appear afterward. **The current script settings do not exactly match every manuscript note**; see [Reproducibility differences](#8-important-reproducibility-differences).

## 1. Download the required data automatically

The large CSV and GIS files are **not uploaded to GitHub**. Instead, the repository includes `code/setup/download_required_data.py`, which downloads the smallest practical subset of the Dallas incident data needed for the primary scripts, and both 2014 Texas Census shapefiles.

**First install Python packages as described in Section 3.** Then, from inside `Dallas_OriginalProject/`, run:

```powershell
python code/setup/download_required_data.py
```

You may use `py` instead of `python` on Windows. The downloader creates `data/` and `shapefiles/` if they do not yet exist and places these files in the exact locations expected by the analysis scripts:

| Automatically created file/folder | Original source | What it contains |
|---|---|---|
| `data/dallas_police_incidents_raw.csv` | [Dallas Open Data: Police Incidents](https://www.dallasopendata.com/Public-Safety/Police-Incidents/qv6i-rri7) | Original **incident-level rows**, limited to the 11 columns needed in the core pipeline and reported dates from **July 1, 2015 to December 31, 2019**. |
| `shapefiles/census_tracts_2014/` | [2014 Texas census tracts](https://www2.census.gov/geo/tiger/TIGER2014/TRACT/tl_2014_48_tract.zip) | `tl_2014_48_tract.shp`, `.shx`, `.dbf`, `.prj` (and `.cpg` if present). |
| `shapefiles/places_2014/` | [2014 Texas places](https://www2.census.gov/geo/tiger/TIGER2014/PLACE/tl_2014_48_place.zip) | `tl_2014_48_place.shp`, `.shx`, `.dbf`, `.prj` (and `.cpg` if present). |
| `data/download_manifest.json` | Generated locally | Download date, requested time window, and source information. |

**No separate shapefile download or unzipping is necessary.** The `.zip` files are downloaded temporarily, then deleted after the required shapefile components are extracted. The incident CSV is downloaded in small pages rather than loading the full dataset into RAM. It is still likely to be larger than GitHub's upload limit, which is fine because it stays on the user's computer.

The 11 incident fields are `beat`, `victimtype`, `x_coordinate`, `y_cordinate`, `reporteddate`, `compethnicity`, `offincident`, `incidentnum`, `servnumid`, `involvement`, and `status`. The spelling **`y_cordinate`** is intentional and matches the original Dallas data. All original offense rows are preserved, including repeated `incidentnum` values; deduplication happens in the preparation scripts.

The default dates are sufficient for the manuscript's stated **2015Q3–2019Q4** period. To obtain the broader Dallas data window (June 2014 through December 2020) instead, use:

```powershell
python code/setup/download_required_data.py --start 2014-06-01 --end 2021-01-01 --force
```

The end date is **exclusive**. Existing downloaded files are skipped unless you add `--force`. You can also specify `--only-incidents` or `--only-shapefiles`.

**Note on exact reproduction:** Dallas Open Data updates this dataset regularly. A fresh download may not yield exactly the same incident count or classifications as an earlier historical extract. Also, the downloader deliberately selects only 11 variables, so the optional `profile_raw_incident_variables.py` script will profile those 11 variables, **not all 86 original fields**.

### Other files needed for additional analyses

**Arrests extension:** The core incident-reporting paper does not need arrests. For the arrests scripts, run this separate downloader *after fixing its project path* (Section 4):

```powershell
python code/arrests/preparation/download_arrest_records.py
```

It downloads [Dallas Open Data: Police Arrests](https://www.dallasopendata.com/Public-Safety/Police-Arrests/sdr7-6v3j) to `data/dallas_police_arrests_raw.csv`.

**Offense classification files:** The incident panel creators require `offincident_classification.py`; certain serious-crime subgroup scripts also require `serious_subgroup_classification.py`. These are original **Python source files**, not datasets. Upload both from your existing local `data/` folder to `code/shared/`. They were not included in the uploaded 38-script set, so their actual contents cannot be reconstructed from this package. Adjust the references to these files as described in Section 4.

## 2. Folder structure

The root of this project is `Dallas_OriginalProject/`, inside the GitHub repository `STAT5200_FinalProject/`. The directory names below match the organized/renamed scripts; the CSV and shapefile base names match the existing code.

```text
STAT5200_FinalProject/
└── Dallas_OriginalProject/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore                       # recommended
    ├── code/
    │   ├── setup/
    │   │   └── download_required_data.py
    │   ├── shared/
    │   │   ├── offincident_classification.py
    │   │   └── serious_subgroup_classification.py
    │   ├── incidents/
    │   │   ├── preparation/
    │   │   ├── diagnostics/
    │   │   ├── descriptives/
    │   │   ├── spatial/
    │   │   └── models/
    │   │       ├── beats/
    │   │       └── tracts/
    │   └── arrests/
    │       ├── preparation/
    │       ├── diagnostics/
    │       ├── figures/
    │       └── models/
    ├── data/
    │   ├── download_manifest.json              # generated by downloader
    │   ├── dallas_police_incidents_raw.csv      # downloaded automatically
    │   ├── dallas_police_arrests_raw.csv       # optional arrests extension
    │   ├── dallas_police_incidents_clean.csv              # generated
    │   ├── dallas_police_incidents_incident_level.csv     # generated
    │   ├── dallas_police_incidents_beat_quarter_panel.csv # generated
    │   ├── dallas_police_incidents_incident_level_tract.csv      # generated
    │   ├── dallas_police_incidents_tract_quarter_panel.csv       # generated
    │   └── dallas_police_incidents_tract_quarter_serious_subgroups.csv # optional/generated
    ├── shapefiles/
    │   ├── census_tracts_2014/
    │   │   ├── tl_2014_48_tract.shp
    │   │   └── ...associated shapefile components
    │   └── places_2014/
    │       ├── tl_2014_48_place.shp
    │       └── ...associated shapefile components
    ├── outputs/
    └── figures/
        ├── panel_descriptives/
        ├── event_study/
        ├── tract_maps/
        ├── missingness_diagnostics/
        ├── robustness/
        └── arrests/
```

The `data/`, `figures/`, and `outputs/` folders can retain the layout already used in the local Dallas project. The data files marked “generated” should be recreated by the scripts; they are not initial downloads.

## 3. Install Python and the packages

Install **Python 3.11 or newer**. In PowerShell, open the **`Dallas_OriginalProject/`** folder (the directory containing `requirements.txt`). Install the project's Python dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python` is not recognized on Windows, replace it with `py`. The plain-text `requirements.txt` lists `pandas`, `numpy`, `matplotlib`, `statsmodels`, `geopandas`, `requests`, and `openpyxl`, including minimum compatible versions. Its purpose is to be read by `pip`; it is **not** a Python script to execute directly.

Optional isolated environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify imports:

```powershell
python -c "import pandas, numpy, matplotlib, statsmodels, geopandas, requests, openpyxl; print('Packages installed')"
```

After installation, **run the automatic downloader** from Section 1:

```powershell
python code/setup/download_required_data.py
```

The script itself requires only Python's standard library and the `requests` package, which is listed in `requirements.txt`.

## 4. Fix local paths in the analysis scripts

The **new downloader is already portable**, and places its files relative to its own location. The other 38 original analysis scripts still contain references to the old local project directory:

```text
C:\Users\Oscar\Dropbox\prj_py\dallasHispanicsCalls
```

Before running the **analysis scripts**, replace the root-directory assignment (`spt_root`, `root`, or `ROOT`) near the top of each script with the full path to your own `Dallas_OriginalProject/` folder. For instance, on Windows:

```python
spt_root = r"C:\Users\YOUR_USERNAME\Downloads\STAT5200_FinalProject\Dallas_OriginalProject"
```

Change the variable name to `root` or `ROOT` where that is what the script uses. **Moving files in GitHub alone does not fix hard-coded paths.** An alternative is to derive the root from each file's location with `pathlib.Path(__file__).resolve().parents[...]`, but the correct parent index depends on the script's folder depth.

The two classification files are expected by older scripts under `data/`. When you move them to `code/shared/`, change references such as:

```python
classification_file = os.path.join(spt_root, "code", "shared", "offincident_classification.py")
subgroup_classification_file = os.path.join(spt_root, "code", "shared", "serious_subgroup_classification.py")
```

The optional Census population-rate scripts contain an embedded Census API key in their original versions. **Remove that key before committing them**, and use a locally supplied key rather than publishing it.

All commands below are to be run from the `Dallas_OriginalProject/` directory. This is a **download-and-run workflow after those path adjustments**, not yet a fully tested one-click replication across all 38 scripts.

## 5. Construct the two incident analysis panels (required first)

Run these in order **after downloading the inputs and setting the local paths in Section 4**. The preparation scripts create the derived CSV datasets read by subsequent regressions and figures. If you've already run the downloader and the large `data/dallas_police_incidents_raw.csv` file exists, do not download it again.

**Step 5.1 — Reduce the raw incident data**

```powershell
python code/incidents/preparation/clean_incident_data.py
```

Reads the full raw incident file in chunks, selects the relevant fields, and writes `data/dallas_police_incidents_clean.csv`.

**Step 5.2 — Verify offense classification and raw incident structure**

These checks are useful before collapsing duplicate incident records:

```powershell
python code/incidents/diagnostics/check_multiple_offenses_per_incident.py
python code/incidents/diagnostics/check_mixed_ethnicity_incidents.py
python code/incidents/diagnostics/check_victim_type_and_ethnicity.py
```

The first identifies multiple offense labels and service IDs on one `incidentnum`; the second finds incident numbers with mixed Hispanic/non-Hispanic complainant coding; the third examines individual-versus-other victim-type and ethnicity coding. They do not replace the main cleaned file.

**Step 5.3 — Construct the beat-quarter panel**

```powershell
python code/incidents/preparation/build_beat_quarter_panel.py
```

Deduplicates incidents by incident number, assigns offense groups, and builds the beat-by-ethnicity-by-quarter outcome panel. Main output: `data/dallas_police_incidents_beat_quarter_panel.csv` (also writes `data/dallas_police_incidents_incident_level.csv` and `outputs/sample_construction_counts.csv`).

**Step 5.4 — Construct the tract-quarter panel**

```powershell
python code/incidents/preparation/build_tract_quarter_panel.py
```

Restricts to the relevant incident/victim records with usable locations, applies the offense definitions, spatially joins incident coordinates to the 2014 Dallas-area census tracts, and builds the balanced tract-by-ethnicity-by-quarter panel. Writes `data/dallas_police_incidents_incident_level_tract.csv`, `data/dallas_police_incidents_tract_quarter_panel.csv`, `outputs/sample_construction_counts_tract.csv`, and `outputs/tract_assignment_diagnostics.csv`.

**Important:** these panels inherit their year and treatment settings from the scripts. Verify them against the paper before proceeding; see Section 8.

### Quick run order for the manuscript

Once Section 5 has generated the two panels, the **manuscript-output scripts** should be run in this order. Each line is explained directly in Section 6:

```powershell
python code/incidents/models/tracts/estimate_baseline_did.py
python code/incidents/descriptives/plot_beat_reporting_trends.py
python code/incidents/descriptives/summarize_tract_incidents.py
python code/incidents/models/tracts/estimate_event_study.py
python code/incidents/spatial/plot_raw_incident_coordinates.py
python code/incidents/spatial/map_incident_patterns_by_tract.py
python code/incidents/diagnostics/plot_incident_missingness.py
```

One execution of the reporting-trends script generates **Figures A1 and A2**; one event-study run generates **Figures A3–A7**; and one tract-map run generates **Figures A9–A12**. Figure A13 uses two separately saved images, which must be combined in the manuscript's LaTeX.

## 6. Reproduce the paper's tables and figures, in manuscript order

The order and captions below correspond to the available 25-page manuscript *dallasHispTrumpPaper (12)*. A script may produce several outputs in one run, so it does not need to be executed a second time for every figure. **Exact manuscript values are not guaranteed from the currently uploaded script settings** (see Section 8).

### Table 1 — Effect of Trump-Era Enforcement on Hispanic Police Reporting: Census Tract Panel

```powershell
python code/incidents/models/tracts/estimate_baseline_did.py
```

Estimates the Hispanic × post-policy interaction for **All, Serious, Violent, Property, Low-level, and Non-criminal** police reports, controlling for tract-by-ethnicity and quarter fixed effects. Standard errors are clustered by census tract. The script **prints** the estimates and a LaTeX table to the terminal; this script does not save a main Table 1 CSV or `.tex` file.

**Required input:** `data/dallas_police_incidents_tract_quarter_panel.csv`.

### Figure A1 — Hispanic Share of Serious Incident Reports

```powershell
python code/incidents/descriptives/plot_beat_reporting_trends.py
```

Plots the Hispanic proportion of serious (violent or property) reports in each quarter, alongside other reporting-trend figures. The relevant output is:

`figures/panel_descriptives/share_hispanic_serious.pdf` (also `.png`).

**Required input:** beat-quarter panel. Note that this is a **beat-panel-based** series; check the selected sample/window if comparing it directly with the manuscript's A1.

### Table 2 — Summary Statistics for Police Incidents in Dallas, by Ethnicity of Complainant

```powershell
python code/incidents/descriptives/summarize_tract_incidents.py
```

Summarizes the incident-level census-tract sample overall and separately for Hispanic and non-Hispanic complainants. Reports shares by offense category, observation counts, and tract coverage, and **prints** a LaTeX summary table to the terminal.

**Required inputs:** `data/dallas_police_incidents_incident_level_tract.csv` and `data/dallas_police_incidents_tract_quarter_panel.csv`.

### Figure A2 — Quarterly Incident Reports by Ethnicity and Offense Type

The **same** `plot_beat_reporting_trends.py` script from Figure A1 produces a four-panel plot showing serious, violent, property, and low-level counts by complainant ethnicity:

`figures/panel_descriptives/main_four_panel_total_counts.pdf` (also `.png`).

### Figures A3–A7 — Quarterly event studies

```powershell
python code/incidents/models/tracts/estimate_event_study.py
```

Estimates one event study for each crime outcome using Hispanic × relative-quarter interactions, tract-by-ethnicity fixed effects, quarter fixed effects, and tract-clustered standard errors. The omitted quarter is **2016Q4**, immediately before 2017Q1. The script prints the event-study estimates and joint pretrend tests and saves 95% confidence-interval plots.

| Manuscript figure | Outcome | Output file (under `figures/event_study/`) |
|---|---|---|
| **A3** | Serious | `event_study_tract_serious.pdf` |
| **A4** | Violent | `event_study_tract_violent.pdf` |
| **A5** | Property | `event_study_tract_property.pdf` |
| **A6** | Low-level | `event_study_tract_low_level.pdf` |
| **A7** | Non-criminal | `event_study_tract_non_criminal.pdf` |

The script also makes `event_study_tract_all.pdf` for the All category, even though it is not one of Figures A3–A7.

### Figure A8 — Raw Spatial Distribution of Dallas Police Incident Coordinates

```powershell
python code/incidents/spatial/plot_raw_incident_coordinates.py
```

Plots valid raw projected x/y incident locations without imposing a beat or census-tract boundary. Output: `figures/dallas_incident_points_xy.pdf` (also `.png`).

**Required input:** `data/dallas_police_incidents_clean.csv`.

### Figures A9–A12 — Census-tract maps

```powershell
python code/incidents/spatial/map_incident_patterns_by_tract.py
```

Uses the tract-assigned incident-level file and the 2014 tract/PLACE shapefiles to generate the spatial choropleths. This one command produces the four manuscript figures, plus other maps.

| Manuscript figure | Map | Output file (under `figures/tract_maps/`) |
|---|---|---|
| **A9** | Hispanic share of all incident reports | `tract_map_share_incidents_hispanic.pdf` |
| **A10** | Hispanic share of serious reports | `tract_map_share_serious_incidents_hispanic.pdf` |
| **A11** | Hispanic share of violent reports | `tract_map_share_violent_incidents_hispanic.pdf` |
| **A12** | Total violent reports | `tract_map_total_violent_incidents.pdf` |

Other available maps include total reports, total serious reports, and (with a separate demographics file) Hispanic residential population shares. The latter is **not** needed for Figures A9–A12.

### Figure A13 — Ethnicity Coding Diagnostics by Outcome Category

```powershell
python code/incidents/diagnostics/plot_incident_missingness.py
```

Reads the cleaned incidents and offense classifications, then generates separate diagnostic plots of overall data quality, missing ethnicity, quarterly unique incidents by offense category, and the Hispanic share among records with valid ethnicity.

The two plot files corresponding to the manuscript's A13 panels are:

- Panel (a): `figures/missingness_diagnostics/hispanic_share_among_valid_ethnicity_incidents.pdf`
- Panel (b): `figures/missingness_diagnostics/unique_incidents_by_outcome_category.pdf`

**The script saves these as separate PDFs**; it does not itself assemble the two-panel Figure A13. Place them side by side in the paper's LaTeX source to obtain that composite figure. The script also creates PNG versions.

## 7. Additional scripts, by folder

The files below are part of the shared codebase but do not all correspond to a separately numbered table or figure in the available manuscript. Run them after the panels have been constructed and use them for supporting diagnostics, alternative specifications, and the arrests extension.

### Incident-data diagnostics: `code/incidents/diagnostics/`

| Script | Purpose |
|---|---|
| `profile_raw_incident_variables.py` | Reads the downloaded incident CSV in chunks and exports distributions for its 11 included variables to `outputs/unique_values_vars.xlsx`. |
| `check_multiple_offenses_per_incident.py` | Detects `incidentnum` values with multiple `offincident` labels or service IDs; exports examples and summaries. |
| `check_mixed_ethnicity_incidents.py` | Finds incident numbers associated with both Hispanic and non-Hispanic ethnicity labels and saves examples. |
| `check_victim_type_and_ethnicity.py` | Audits missing and mixed victim-type labels against complainant ethnicity. |
| `plot_incident_missingness.py` | Produces missing-data and ethnicity-coding figures; also used for Appendix Figure A13. |
| `check_beat_codes_against_gis.py` | Downloads the official Dallas police-beat reference from the City GIS service and compares beat codes with the incident file. |

### Incident descriptives: `code/incidents/descriptives/`

| Script | Purpose |
|---|---|
| `plot_beat_reporting_trends.py` | Makes quarterly incident-count, mean-log-count, Hispanic-share, and other beat-panel trend figures; also used for A1–A2. |
| `summarize_tract_incidents.py` | Prints incident/ethnicity summary statistics and the LaTeX table used for Table 2. |
| `translate_did_effect_to_report_counts.py` | Converts a specified log DiD coefficient into an implied percentage change and approximate lost serious-crime reports; the coefficient is hard-coded and should be checked against Table 1. |

### Spatial scripts: `code/incidents/spatial/`

| Script | Purpose |
|---|---|
| `plot_raw_incident_coordinates.py` | Plots unadjusted incident locations; used for A8. |
| `plot_incident_coordinates_by_beat.py` | Plots unique incident locations color-coded by their recorded police beat for geographic checks. |
| `inspect_dallas_place_boundary.py` | Inspects the 2014 Census PLACE file and saves a Dallas municipal-boundary map. |
| `map_incident_patterns_by_tract.py` | Produces the tract-level Hispanic-share and offense-count maps; used for A9–A12. |

### Beat-level models: `code/incidents/models/beats/`

| Script | Purpose |
|---|---|
| `estimate_baseline_did.py` | Fits baseline beat-by-ethnicity and quarter fixed-effects DiD models, clustered by beat; saves `outputs/baseline_did_results.csv` and a LaTeX text table. |
| `estimate_alternative_did_specs.py` | Tests alternative beat-quarter fixed effects, local trends, and count transformations; saves wide/long regression tables. |
| `estimate_event_study.py` | Produces beat-level event-study coefficients, joint pretrend tests, and `figures/event_study/event_study_<outcome>.pdf` plots. |

These are **beat-based robustness/comparison** specifications; the manuscript's Table 1 and Figures A3–A7 use **tract-based** results.

### Tract-level models: `code/incidents/models/tracts/`

| Script | Purpose |
|---|---|
| `estimate_baseline_did.py` | Fits the primary tract-quarter Hispanic × post DiD and prints Table 1. |
| `estimate_event_study.py` | Fits tract event studies and prints pretrend tests; produces A3–A7. |
| `compare_fixed_effect_specifications.py` | Compares models with no fixed effects, tract fixed effects only, and full tract-by-ethnicity and quarter fixed effects; prints LaTeX tables. |
| `estimate_serious_subgroups_rule_based.py` | Defines murder/financial/nonfinancial subgroups using text rules, builds subgroup counts, saves classification audits, and estimates subgroup DiD. |
| `estimate_serious_subgroups_classified.py` | Uses explicit offense lists for the same serious-crime subgroup exercise and validates the classification partition. |
| `compare_log_ols_and_poisson.py` | Compares log(1 + count) OLS and Poisson regressions for serious-crime subgroups. |
| `compare_poisson_fixed_effect_structures.py` | Compares alternative Poisson fixed-effect structures with the log-count OLS model. |
| `estimate_reported_crime_rate_did.py` | Downloads 2016 ACS tract populations by ethnicity, constructs incident rates per 100 residents, and estimates rate-based DiD models. |
| `compare_poisson_population_offsets.py` | Compares unadjusted count Poisson with models using fixed-2016 and time-varying ACS population offsets. |
| `analyze_rate_dispersion_and_sensitivity.py` | Examines rate dispersion, small-population sensitivity, population thresholds, and alternative rate/count estimates; saves robustness plots. |
| `estimate_uncollapsed_rows_did.py` | Rebuilds tract-quarter outcomes by counting every retained row rather than unique incident numbers, then estimates DiD and reports duplicate-row diagnostics. |

**Warning about overwrite conflicts:** `estimate_serious_subgroups_rule_based.py` and `estimate_serious_subgroups_classified.py` currently write to the **same** filenames, including `data/dallas_police_incidents_tract_quarter_serious_subgroups.csv` and `outputs/did_serious_subgroups_results.csv`. Running the second overwrites the first. Rename those output paths if you want to retain both sets of results.

### Arrests data preparation and diagnostics

Run the downloader if the original arrest CSV has not already been saved:

```powershell
python code/arrests/preparation/download_arrest_records.py
python code/arrests/diagnostics/profile_raw_arrest_variables.py
python code/arrests/diagnostics/check_arrestee_race_ethnicity.py
```

| Script | Purpose |
|---|---|
| `code/arrests/preparation/download_arrest_records.py` | Downloads Dallas arrest data and exports the original schema/metadata. |
| `code/arrests/diagnostics/profile_raw_arrest_variables.py` | Profiles arrest variables, IDs, missingness, and repeated values in an Excel workbook. |
| `code/arrests/diagnostics/check_arrestee_race_ethnicity.py` | Cross-tabulates race versus ethnicity fields to check how Hispanic arrestees are coded. |

### Arrests figures and models

Run the figure scripts after you have `data/dallas_police_arrests_raw.csv`; the last four listed below also use the tract-assigned incident-level dataset.

```powershell
python code/arrests/figures/plot_hispanic_arrest_share_by_quarter.py
python code/arrests/figures/plot_arrestees_for_nonhispanic_reporters.py
python code/arrests/figures/compare_arrestee_share_by_reporter_ethnicity.py
python code/arrests/models/estimate_arrestee_level_did.py
python code/arrests/models/estimate_incident_level_did.py
```

| Script | Purpose |
|---|---|
| `plot_hispanic_arrest_share_by_quarter.py` | Plots quarterly Hispanic share of unique Dallas arrests (`figures/arrests/share_hispanic_arrests_by_quarter_2015q3_2018q4.pdf`). |
| `plot_arrestees_for_nonhispanic_reporters.py` | Links arrestees to incidents reported by non-Hispanic complainants, plotting Hispanic arrestee shares and counts. |
| `compare_arrestee_share_by_reporter_ethnicity.py` | Compares Hispanic arrestee shares across incidents reported by Hispanic and non-Hispanic complainants. |
| `estimate_arrestee_level_did.py` | Fits a DiD for Hispanic arrestee classification among linked arrests, with inference at the incident level. |
| `estimate_incident_level_did.py` | Aggregates multiple arrests into an incident-level outcome and estimates the linked-incident DiD. |

These are **additional analyses**, not numbered outputs in the available 25-page manuscript. Their figures and tables can be added to a future appendix if desired.

## 8. Important reproducibility differences

The following issues were identified by checking the **uploaded code** against the **available manuscript**. Address them before claiming a complete exact reproduction:

1. **Analysis window differs.** The manuscript's Table 1 note states **2015Q3–2019Q4**. The currently uploaded beat and tract panel-construction scripts instead select **2015Q4–2018Q4**. The reported Table 1 sample size of **10,166** is consistent with a balanced panel of **391 tracts × 2 ethnicity groups × 13 quarters**, i.e., the shorter 2015Q4–2018Q4 window, not 2015Q3–2019Q4. Some appendix plots also use the shorter period. Before claiming an exact reproduction, identify which window generated the submitted estimates and make the manuscript note and scripts agree; changing dates without checking sample sizes will not necessarily reproduce the table.
2. **Tract treatment-date settings differ.** `build_tract_quarter_panel.py` assigns `policy_date` several times; its **last active assignment is 2018-04-01**, overriding earlier 2017 dates. `code/incidents/models/tracts/estimate_baseline_did.py` also currently defines `post` using **2018-04-01**, whereas the manuscript's Table 1 defines treatment beginning **2017Q1**, and the tract event-study uses **2017Q1**. The same period indicator must be used throughout a definitive run. In particular, update the tract builder and tract baseline model consistently if the goal is the published 2017Q1 specification.
3. **Beat construction uses another date.** The beat panel builder contains a `2017-02-20` policy-date setting; the beat baseline DiD independently assigns post status from `2017-01-01`. This difference should be documented when interpreting the generated post variables.
4. **Classification dependencies must be supplied.** `offincident_classification.py` and `serious_subgroup_classification.py` are not included in the 38 uploaded analysis scripts. Without these, core cleaning/subgroup commands will fail. Include the exact files used for the paper.
5. **Outputs can overwrite one another.** Two serious-subgroup scripts share filenames; preserve one set before running the other or change their output names.
6. **Census API keys must be secured.** Three population-rate scripts include a hard-coded key. Remove/rotate it and load an authorized key from the local environment before publishing these scripts.
7. **Live-source changes may affect results.** Police incidents, arrests, the City GIS lookup, and ACS API responses are externally hosted and can change or be revised. The download script has only been integration-tested against simulated responses; the complete reorganized pipeline has not been run against real Dallas files, so the full pipeline is not yet execution-verified.
8. **Figure A13 is assembled from two PDFs.** The missingness script does not automatically generate the final composite figure.

## 9. Sharing the repository

Publish the **Python scripts, the downloader, the README, requirements.txt, .gitignore, and reproducible figures/tables**. The raw incident file is very large and may contain sensitive information, so avoid committing raw downloads, processed person/incident-level exports, virtual environments, or private API keys. Keep these locally and explain where to obtain the original data.

A **ready-to-use `.gitignore`** is included with this package. It ignores the downloaded incident CSV, generated tabular microdata, Census shapefile components, temporary files, and local `.venv/` folder. You can commit the empty directory placeholders such as `data/.gitkeep` if needed. Make sure the original classification Python files are committed under `code/shared/`, since those are necessary to reconstruct the panel.

## Data sources

- [Dallas Open Data, Police Incidents](https://www.dallasopendata.com/Public-Safety/Police-Incidents/qv6i-rri7)
- [Dallas Open Data, Police Arrests](https://www.dallasopendata.com/Public-Safety/Police-Arrests/sdr7-6v3j)
- [U.S. Census 2014 TIGER/Line Texas Census Tracts](https://www2.census.gov/geo/tiger/TIGER2014/TRACT/tl_2014_48_tract.zip)
- [U.S. Census 2014 TIGER/Line Texas Places](https://www2.census.gov/geo/tiger/TIGER2014/PLACE/tl_2014_48_place.zip)
- [U.S. Census Bureau ACS data API](https://www.census.gov/data/developers/data-sets/acs-5year.html)
