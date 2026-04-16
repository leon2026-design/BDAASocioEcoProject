"""
Merge WHO alcohol consumption data from a local CSV into the extended dataset.

Source file : WHO_Alcohol_Consumption_Data(in).csv
             (downloaded from WHO Global Health Observatory)
Indicator   : SA_0000001688 — Total alcohol per capita (15+) consumption,
              three-year average (litres of pure alcohol per year)
Sex filter  : Both sexes (SEX_BTSX) — the only dimension present in the file

The file contains annual estimates from 2000–2022, giving direct year-level
coverage across the full panel window.  Where a country-year is still absent
we forward-fill within a 4-year window only.

This script uses ONLY the Python standard library (csv, collections) so it
runs under strict Windows Application Control policies that block freshly-
downloaded native-extension DLLs.
"""

import sys
import csv

LOCAL_CSV   = "WHO_Alcohol_Consumption_Data(in).csv"
BASE_FILE   = "suicide_socioeconomic_extended.csv"
OUTPUT_FILE = "suicide_socioeconomic_extended.csv"
YEAR_MIN, YEAR_MAX = 2000, 2020

# ──────────────────────────────────────────────────────────────────────────────
# 1. Read the local WHO CSV
# ──────────────────────────────────────────────────────────────────────────────
print(f"Reading {LOCAL_CSV} …")
alc_lookup = {}   # (country_code, year) → float

with open(LOCAL_CSV, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    for row in reader:
        # Keep only the "Both sexes" rows (only dimension present, but be explicit)
        if row.get("Dim1ValueCode", "") not in ("SEX_BTSX", ""):
            continue
        code = row.get("SpatialDimValueCode", "").strip()
        if not code:
            continue
        try:
            year = int(row["Period"])
        except (KeyError, ValueError):
            continue
        if year < YEAR_MIN or year > YEAR_MAX:
            continue
        raw = row.get("FactValueNumeric", "")
        if raw.strip() == "":
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        # If somehow there are duplicates, use the first value
        if (code, year) not in alc_lookup:
            alc_lookup[(code, year)] = val

countries_found = len({k[0] for k in alc_lookup})
print(f"  Loaded {len(alc_lookup):,} country-year values | {countries_found} countries")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Read base CSV and forward-fill any remaining gaps (max 4 years)
# ──────────────────────────────────────────────────────────────────────────────
print(f"Reading base file: {BASE_FILE} …")
with open(BASE_FILE, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    base_rows = list(reader)
    base_cols = reader.fieldnames or []

if not base_rows:
    print("ERROR: Base file is empty.")
    sys.exit(1)

print(f"  Base file rows : {len(base_rows):,}")

skeleton = sorted(
    {(r["country_code"], int(r["Year"])) for r in base_rows
     if r.get("country_code") and r.get("Year")}
)

alc_filled = {}
last_val   = {}
for code, year in skeleton:
    direct = alc_lookup.get((code, year))
    if direct is not None:
        alc_filled[(code, year)] = direct
        last_val[code] = (year, direct)
    elif code in last_val:
        prev_year, prev_val = last_val[code]
        if year - prev_year <= 4:
            alc_filled[(code, year)] = prev_val

n_total  = len(skeleton)
n_filled = len(alc_filled)
print(f"  Coverage after forward-fill: {n_filled}/{n_total} "
      f"({100 * n_filled / n_total:.1f} %)")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Write updated CSV
# ──────────────────────────────────────────────────────────────────────────────
out_cols = [c for c in base_cols if c != "alcohol_consumption"] + ["alcohol_consumption"]

n_added = 0
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=out_cols)
    writer.writeheader()
    for row in base_rows:
        out_row = {c: row.get(c, "") for c in out_cols}
        try:
            key = (row["country_code"], int(row["Year"]))
        except (KeyError, ValueError):
            key = None
        if key and key in alc_filled:
            out_row["alcohol_consumption"] = f"{alc_filled[key]:.4f}"
            n_added += 1
        else:
            out_row["alcohol_consumption"] = ""
        writer.writerow(out_row)

print(f"\nSaved : {OUTPUT_FILE}")
print(f"Rows with alcohol data written: {n_added} / {len(base_rows)}")
print(f"Columns: {out_cols}")
