"""
Compare alcohol_consumption values in suicide_socioeconomic_extended.csv
against FactValueNumeric in WHO_Alcohol_Consumption_Data(in).csv.

Rows that were forward-filled (no direct WHO source entry for that year)
are flagged separately. Rows with a direct source match are checked for
numeric agreement within a tolerance of 0.0001.
"""
import csv

WHO_FILE = "WHO_Alcohol_Consumption_Data(in).csv"
EXT_FILE = "suicide_socioeconomic_extended.csv"
YEAR_MIN, YEAR_MAX = 2000, 2020

# ── Load WHO source ──────────────────────────────────────────────────────────
who = {}
with open(WHO_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row.get("Dim1ValueCode", "") not in ("SEX_BTSX", ""):
            continue
        code = row.get("SpatialDimValueCode", "").strip()
        raw  = row.get("FactValueNumeric", "").strip()
        if not code or not raw:
            continue
        try:
            year = int(row["Period"])
            val  = float(raw)
        except ValueError:
            continue
        if YEAR_MIN <= year <= YEAR_MAX:
            who[(code, year)] = val

# ── Load extended CSV ────────────────────────────────────────────────────────
ext = {}
country_name = {}
with open(EXT_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        code = row.get("country_code", "").strip()
        alc  = row.get("alcohol_consumption", "").strip()
        name = row.get("country", "").strip()
        if not code or not alc:
            continue
        try:
            year = int(row["Year"])
            val  = float(alc)
        except ValueError:
            continue
        ext[(code, year)] = val
        country_name[code] = name

# ── Compare ──────────────────────────────────────────────────────────────────
exact_match   = []
mismatches    = []
forward_filled = []

for key, ext_val in sorted(ext.items()):
    who_val = who.get(key)
    if who_val is None:
        forward_filled.append(key)
        continue
    diff = abs(ext_val - who_val)
    if diff > 0.0001:
        mismatches.append((key[0], country_name.get(key[0], ""), key[1],
                           who_val, ext_val, diff))
    else:
        exact_match.append(key)

mismatches.sort(key=lambda x: -x[5])

print(f"WHO source rows loaded       : {len(who):,}")
print(f"Extended CSV rows with value : {len(ext):,}")
print(f"  Directly matched           : {len(exact_match):,}")
print(f"  Forward-filled (no source) : {len(forward_filled):,}")
print(f"  Mismatches (diff > 0.0001) : {len(mismatches):,}")

if mismatches:
    print()
    print(f"{'Code':<6}  {'Country':<35} {'Year'}  {'WHO value':>10}  {'Extended':>10}  {'Diff':>10}")
    print("-" * 85)
    for code, name, year, w, e, d in mismatches:
        print(f"{code:<6}  {name:<35} {year}  {w:>10.4f}  {e:>10.4f}  {d:>10.6f}")
else:
    print("\nAll directly-matched rows agree within tolerance.")

if forward_filled:
    forward_countries = sorted({k[0] for k in forward_filled})
    print(f"\nForward-filled countries ({len(forward_countries)}): {forward_countries[:20]}")
