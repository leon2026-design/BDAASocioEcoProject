import pandas as pd

# Data pipeline order:
#   1. merge_datasets.py      -> suicide_socioeconomic_merged.csv
#   2. merge_extended.py      -> suicide_socioeconomic_extended.csv  (this file)
#   3. add_alcohol_data.py    -> appends alcohol_consumption column (WHO GHO API)

NEW_WB_FILE  = "f19651ba-ebb9-4ce8-9a56-95c8f2a01b0b_Data.csv"
BASE_MERGED  = "suicide_socioeconomic_merged.csv"
OUTPUT_FILE  = "suicide_socioeconomic_extended.csv"

SERIES_RENAME = {
    "Domestic general government health expenditure (% of GDP)": "govt_health_exp_pct_gdp",
    "Current health expenditure (% of GDP)":                    "health_exp_pct_gdp",
    "Poverty headcount ratio at $3.00 a day (2021 PPP) (% of population)": "poverty_headcount_300",
    "Educational attainment, at least completed upper secondary, population 25+, total (%) (cumulative)": "edu_upper_secondary_pct",
}

# ------------------------------------------------------------------
# STEP 1: Load new World Bank file
# ------------------------------------------------------------------
wb = pd.read_csv(NEW_WB_FILE)

# Drop trailing blank rows (Series Name is NaN in World Bank exports)
wb = wb.dropna(subset=["Series Name"])

# Keep only the four target series
wb = wb[wb["Series Name"].isin(SERIES_RENAME.keys())].copy()

# ------------------------------------------------------------------
# STEP 2: Melt wide → long (one row per country/year/series)
# ------------------------------------------------------------------
id_cols   = ["Country Name", "Country Code", "Series Name"]
year_cols = [c for c in wb.columns if "[YR" in c]

wb_long = wb.melt(id_vars=id_cols, value_vars=year_cols,
                  var_name="Year", value_name="Value")

wb_long["Year"]  = wb_long["Year"].str.extract(r"(\d{4})").astype(int)
wb_long["Value"] = wb_long["Value"].replace("..", pd.NA)
wb_long["Value"] = pd.to_numeric(wb_long["Value"], errors="coerce")

# Restrict to years present in the base merged file
wb_long = wb_long[(wb_long["Year"] >= 2000) & (wb_long["Year"] <= 2020)]

# ------------------------------------------------------------------
# STEP 3: Pivot so each series becomes its own column
# ------------------------------------------------------------------
wb_pivot = wb_long.pivot_table(
    index=["Country Code", "Year"],
    columns="Series Name",
    values="Value",
    aggfunc="first"
).reset_index()

wb_pivot = wb_pivot.rename(columns={"Country Code": "country_code"})
wb_pivot = wb_pivot.rename(columns=SERIES_RENAME)

# Flatten column index name leftover from pivot
wb_pivot.columns.name = None

print("New World Bank features — shape:", wb_pivot.shape)
print("Missing values per column:")
print(wb_pivot.isnull().sum())

# ------------------------------------------------------------------
# STEP 4: Merge onto the existing suicide_socioeconomic_merged.csv
# ------------------------------------------------------------------
base = pd.read_csv(BASE_MERGED)

extended = pd.merge(base, wb_pivot,
                    on=["country_code", "Year"],
                    how="left")    # left join: keep all existing rows

# ------------------------------------------------------------------
# STEP 5: Save
# ------------------------------------------------------------------
extended.to_csv(OUTPUT_FILE, index=False)
print(f"\nExtended dataset saved as {OUTPUT_FILE}")
print("Shape:", extended.shape)
print("\nColumns:", list(extended.columns))
print("\nMissing values in new columns:")
new_cols = list(SERIES_RENAME.values())
print(extended[new_cols].isnull().sum())
print("\nSample rows:")
print(extended.head())
