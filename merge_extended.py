import pandas as pd

# Data pipeline order:
#   1. merge_datasets.py      -> suicide_socioeconomic_merged.csv
#   2. merge_extended.py      -> suicide_socioeconomic_extended.csv  (this file)
#   3. add_alcohol_data.py    -> appends alcohol_consumption column (WHO GHO API)

NEW_WB_FILE  = "f19651ba-ebb9-4ce8-9a56-95c8f2a01b0b_Data.csv"
BASE_MERGED  = "suicide_socioeconomic_merged.csv"
OUTPUT_FILE  = "suicide_socioeconomic_extended.csv"

# Series from the original large World Bank file
SERIES_RENAME = {
    "Domestic general government health expenditure (% of GDP)": "govt_health_exp_pct_gdp",
    "Current health expenditure (% of GDP)":                    "health_exp_pct_gdp",
    "Poverty headcount ratio at $3.00 a day (2021 PPP) (% of population)": "poverty_headcount_300",
    "Educational attainment, at least completed upper secondary, population 25+, total (%) (cumulative)": "edu_upper_secondary_pct",
}

# New datasets in Data/ — each file has one series; map series name -> output column name
NEW_DATA_FILES = {
    "Data/YouthUnemployment.csv":        "youth_unemployment",
    "Data/UrbanizationRate.csv":         "urban_population_pct",
    "Data/AgeDependency.csv":            "age_dependency_old",
    "Data/CoverageSocialProtection.csv": "social_protection_coverage",
    "Data/EmploymentAgriculture.csv":    "employment_agriculture",
}


def melt_wb_file(filepath, col_name, year_min=2006, year_max=2020):
    """Load a wide World Bank CSV, melt to long, return (country_code, Year, col_name)."""
    df = pd.read_csv(filepath)
    df = df.dropna(subset=["Series Name"])
    id_cols   = ["Country Code"]
    year_cols = [c for c in df.columns if "[YR" in c]
    long = df.melt(id_vars=id_cols, value_vars=year_cols,
                   var_name="Year", value_name=col_name)
    long["Year"]    = long["Year"].str.extract(r"(\d{4})").astype(int)
    long[col_name]  = long[col_name].replace("..", pd.NA)
    long[col_name]  = pd.to_numeric(long[col_name], errors="coerce")
    long = long[(long["Year"] >= year_min) & (long["Year"] <= year_max)]
    long = long.rename(columns={"Country Code": "country_code"})
    return long[["country_code", "Year", col_name]]


# ------------------------------------------------------------------
# STEP 1: Load original World Bank file
# ------------------------------------------------------------------
wb = pd.read_csv(NEW_WB_FILE)
wb = wb.dropna(subset=["Series Name"])
wb = wb[wb["Series Name"].isin(SERIES_RENAME.keys())].copy()

id_cols   = ["Country Name", "Country Code", "Series Name"]
year_cols = [c for c in wb.columns if "[YR" in c]

wb_long = wb.melt(id_vars=id_cols, value_vars=year_cols,
                  var_name="Year", value_name="Value")
wb_long["Year"]  = wb_long["Year"].str.extract(r"(\d{4})").astype(int)
wb_long["Value"] = wb_long["Value"].replace("..", pd.NA)
wb_long["Value"] = pd.to_numeric(wb_long["Value"], errors="coerce")
wb_long = wb_long[(wb_long["Year"] >= 2000) & (wb_long["Year"] <= 2020)]

wb_pivot = wb_long.pivot_table(
    index=["Country Code", "Year"],
    columns="Series Name",
    values="Value",
    aggfunc="first"
).reset_index()
wb_pivot = wb_pivot.rename(columns={"Country Code": "country_code"})
wb_pivot = wb_pivot.rename(columns=SERIES_RENAME)
wb_pivot.columns.name = None

print("Original WB features — shape:", wb_pivot.shape)

# ------------------------------------------------------------------
# STEP 2: Load and merge new Data/ files
# ------------------------------------------------------------------
base = pd.read_csv(BASE_MERGED)

extended = pd.merge(base, wb_pivot, on=["country_code", "Year"], how="left")

for filepath, col_name in NEW_DATA_FILES.items():
    new_df = melt_wb_file(filepath, col_name)
    extended = pd.merge(extended, new_df, on=["country_code", "Year"], how="left")
    print(f"Merged {col_name}: {extended[col_name].notna().sum()} non-null rows")

# ------------------------------------------------------------------
# STEP 3: Save
# ------------------------------------------------------------------
extended.to_csv(OUTPUT_FILE, index=False)
print(f"\nExtended dataset saved as {OUTPUT_FILE}")
print("Shape:", extended.shape)
print("\nColumns:", list(extended.columns))
print("\nMissing values per column:")
print(extended.isnull().sum())
