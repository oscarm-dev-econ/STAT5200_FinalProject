# Downloads the Dallas Police incident fields and historical dates needed for the analysis.
# Downloads the 2014 Texas census-tract and PLACE shapefiles and extracts their GIS components.
# Saves everything under this repository's data/ and shapefiles/ folders without using local user paths.

from pathlib import Path
from datetime import date, datetime, timezone
import argparse
import csv
import io
import json
import os
import tempfile
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SHAPE_DIR = ROOT / "shapefiles"

INCIDENT_DATASET = "qv6i-rri7"
INCIDENT_PAGE = "https://www.dallasopendata.com/Public-Safety/Police-Incidents/qv6i-rri7"
INCIDENT_API = f"https://www.dallasopendata.com/resource/{INCIDENT_DATASET}.csv"
INCIDENT_COUNT_API = f"https://www.dallasopendata.com/resource/{INCIDENT_DATASET}.json"
INCIDENT_METADATA = f"https://www.dallasopendata.com/api/views/{INCIDENT_DATASET}.json"

INCIDENT_COLUMNS = [
    "beat", "victimtype", "x_coordinate", "y_cordinate", "reporteddate",
    "compethnicity", "offincident", "incidentnum", "servnumid", "involvement", "status",
]

SHAPEFILES = [
    (
        "census_tracts_2014", "tl_2014_48_tract",
        "https://www2.census.gov/geo/tiger/TIGER2014/TRACT/tl_2014_48_tract.zip",
    ),
    (
        "places_2014", "tl_2014_48_place",
        "https://www2.census.gov/geo/tiger/TIGER2014/PLACE/tl_2014_48_place.zip",
    ),
]
REQUIRED_SHAPE_EXTENSIONS = (".shp", ".shx", ".dbf", ".prj")
ALLOWED_SHAPE_EXTENSIONS = REQUIRED_SHAPE_EXTENSIONS + (".cpg",)


def make_session():
    session = requests.Session()
    retry = Retry(
        total=5, connect=5, read=5, backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "Dallas-Police-Reporting-Academic-Replication/1.0"})
    return session


def download_incidents(session, start, end, page_size, force):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / "dallas_police_incidents_raw.csv"

    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"Incidents: already present ({destination.stat().st_size / 1048576:.1f} MB). Skipping.")
        print("  Use --force to replace it with a fresh download.")
        return {"status": "skipped", "file": str(destination.relative_to(ROOT))}

    with session.get(INCIDENT_METADATA, timeout=90) as response:
        response.raise_for_status()
        metadata = response.json()
    available_columns = {item.get("fieldName") for item in metadata.get("columns", [])}
    missing = [column for column in INCIDENT_COLUMNS if column not in available_columns]
    if missing:
        raise RuntimeError("Dallas dataset column names have changed: " + ", ".join(missing))

    where = f"reporteddate >= '{start}T00:00:00' AND reporteddate < '{end}T00:00:00'"
    with session.get(INCIDENT_COUNT_API, params={"$select": "count(*)", "$where": where}, timeout=90) as response:
        response.raise_for_status()
        result = response.json()
    expected = int(result[0]["count"])
    if expected <= 0:
        raise RuntimeError("The incident query returned zero rows. Check the date range and source API.")

    print(f"Incidents: downloading {expected:,} rows ({start} through the day before {end}).")
    print("  Only 11 necessary columns are downloaded; incident rows are NOT deduplicated.")
    temp_path = None
    rows_written = 0
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".part",
                                         prefix="dallas_incidents_", dir=DATA_DIR, delete=False) as out:
            temp_path = Path(out.name)
            writer = csv.DictWriter(out, fieldnames=INCIDENT_COLUMNS, extrasaction="ignore")
            writer.writeheader()

            offset = 0
            while offset < expected:
                params = {
                    "$select": ",".join(INCIDENT_COLUMNS),
                    "$where": where,
                    "$order": ":id",
                    "$limit": page_size,
                    "$offset": offset,
                }
                with session.get(INCIDENT_API, params=params, stream=True, timeout=(30, 240)) as response:
                    response.raise_for_status()
                    response.raw.decode_content = True
                    stream = io.TextIOWrapper(response.raw, encoding="utf-8-sig", newline="")
                    reader = csv.DictReader(stream)
                    if not reader.fieldnames or set(reader.fieldnames) != set(INCIDENT_COLUMNS):
                        raise RuntimeError(f"Unexpected incident column names: {reader.fieldnames}")
                    page_rows = 0
                    for row in reader:
                        writer.writerow(row)
                        page_rows += 1
                if page_rows == 0:
                    raise RuntimeError(f"The Dallas API returned no data at offset {offset:,} before completion.")
                offset += page_rows
                rows_written += page_rows
                print(f"  {rows_written:,} / {expected:,} rows", end="\r", flush=True)
                if page_rows < page_size and rows_written < expected:
                    raise RuntimeError("A partial page arrived before the expected row count was reached.")

        if rows_written != expected:
            raise RuntimeError(f"Row count changed during download: expected {expected:,}, got {rows_written:,}.")
        os.replace(temp_path, destination)
        print(f"\nSaved: {destination} ({destination.stat().st_size / 1048576:.1f} MB)")
        return {
            "status": "downloaded", "file": str(destination.relative_to(ROOT)),
            "records": rows_written, "columns": INCIDENT_COLUMNS, "date_start": start, "date_end_exclusive": end,
            "source": INCIDENT_PAGE, "source_last_updated": metadata.get("rowsUpdatedAt"),
        }
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def download_shapefile(session, folder_name, basename, url, force):
    target_dir = SHAPE_DIR / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)
    required = [target_dir / (basename + ext) for ext in REQUIRED_SHAPE_EXTENSIONS]
    if all(path.exists() and path.stat().st_size > 0 for path in required) and not force:
        print(f"Shapefile: {basename} already extracted. Skipping.")
        return {"status": "skipped", "folder": str(target_dir.relative_to(ROOT))}
    print(f"Shapefile: downloading {basename} from the Census Bureau.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".zip", dir=target_dir,
                                         prefix="census_", delete=False) as out:
            temp_path = Path(out.name)
            with session.get(url, stream=True, timeout=(30, 240)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)

        with zipfile.ZipFile(temp_path) as archive:
            matching = {}
            for member in archive.infolist():
                name = Path(member.filename).name
                if name.lower() in {basename.lower() + ext for ext in ALLOWED_SHAPE_EXTENSIONS}:
                    matching[Path(name).suffix.lower()] = member
            missing_exts = [ext for ext in REQUIRED_SHAPE_EXTENSIONS if ext not in matching]
            if missing_exts:
                raise RuntimeError(f"Census archive {basename} is missing: {missing_exts}")
            for extension, member in matching.items():
                destination = target_dir / (basename + extension)
                part = destination.with_name(destination.name + ".part")
                try:
                    with archive.open(member) as source, part.open("wb") as out:
                        while True:
                            block = source.read(1024 * 1024)
                            if not block:
                                break
                            out.write(block)
                    os.replace(part, destination)
                finally:
                    if part.exists():
                        part.unlink()
        print(f"Saved: {target_dir.relative_to(ROOT)}/ ({', '.join(sorted(matching))})")
        return {"status": "downloaded", "folder": str(target_dir.relative_to(ROOT)), "source": url}
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Download the Dallas incidents and 2014 Texas GIS files.")
    parser.add_argument("--start", default="2015-07-01", help="First incident reported date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2020-01-01", help="Exclusive final incident date (YYYY-MM-DD).")
    parser.add_argument("--page-size", type=int, default=10000, help="Dallas API page size (1-50000).")
    parser.add_argument("--force", action="store_true", help="Overwrite already downloaded files.")
    parser.add_argument("--only-incidents", action="store_true", help="Skip the Census shapefiles.")
    parser.add_argument("--only-shapefiles", action="store_true", help="Skip the Dallas incidents.")
    args = parser.parse_args()

    try:
        start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    except ValueError as error:
        parser.error(f"Use YYYY-MM-DD for dates: {error}")
    if start >= end:
        parser.error("--start must be earlier than --end")
    if not 1 <= args.page_size <= 50000:
        parser.error("--page-size must be between 1 and 50000")
    if args.only_incidents and args.only_shapefiles:
        parser.error("Use only one of --only-incidents and --only-shapefiles")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SHAPE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_vintage_notice": "Dallas Police Incidents are updated by the City; current extracts may differ from historical snapshots.",
    }
    session = make_session()
    try:
        if not args.only_shapefiles:
            manifest["incidents"] = download_incidents(session, start.isoformat(), end.isoformat(), args.page_size, args.force)
        if not args.only_incidents:
            manifest["shapefiles"] = [
                download_shapefile(session, folder, basename, url, args.force)
                for folder, basename, url in SHAPEFILES
            ]
    finally:
        session.close()

    with (DATA_DIR / "download_manifest.json").open("w", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)
    print("\nFinished. Files are in this repository's data/ and shapefiles/ folders.")


if __name__ == "__main__":
    main()
