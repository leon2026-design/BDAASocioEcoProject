import pandas as pd

# -----------------------------
# FILE PATHS
# -----------------------------
world_bank_file = "85d4dbba-d3fc-46fd-8825-17f315efb191_Data.csv"
who_file = "WHOMortalityDatabase_Deaths_sex_age_a_country_area_year-Self-inflicted injuries_26th March 2026 18_50 (1).csv"

# -----------------------------
# STEP 1: LOAD WORLD BANK DATA
# -----------------------------
wb = pd.read_csv(world_bank_file)

keep_series = [
    "Unemployment, total (% of total labor force) (modeled ILO estimate)",
    "GDP per capita (current US$)",
    "Gini index"
]

wb = wb[wb["Series Name"].isin(keep_series)].copy()

# -----------------------------
# STEP 2: RESHAPE WORLD BANK DATA
# -----------------------------
id_cols = ["Country Name", "Country Code", "Series Name", "Series Code"]
year_cols = [col for col in wb.columns if "[YR" in col]

wb_long = wb.melt(
    id_vars=id_cols,
    value_vars=year_cols,
    var_name="Year",
    value_name="Value"
)

wb_long["Year"] = wb_long["Year"].str.extract(r"(\d{4})").astype(int)
wb_long["Value"] = wb_long["Value"].replace("..", pd.NA)
wb_long["Value"] = pd.to_numeric(wb_long["Value"], errors="coerce")

# -----------------------------
# STEP 3: PIVOT SO EACH VARIABLE IS A COLUMN
# -----------------------------
wb_final = wb_long.pivot_table(
    index=["Country Name", "Country Code", "Year"],
    columns="Series Name",
    values="Value",
    aggfunc="first"
).reset_index()

wb_final = wb_final.rename(columns={
    "Country Name": "country",
    "Country Code": "country_code",
    "Unemployment, total (% of total labor force) (modeled ILO estimate)": "unemployment",
    "GDP per capita (current US$)": "gdp_per_capita",
    "Gini index": "gini"
})

wb_final = wb_final[(wb_final["Year"] >= 2000) & (wb_final["Year"] <= 2020)]

wb_final.to_csv("world_bank_clean.csv", index=False)
print("World Bank cleaned file saved as world_bank_clean.csv")
print(wb_final.head())


# =========================================================
# CLEAN WHO SUICIDE DATA
# =========================================================

# WHO file has 6 metadata lines at the top.
# index_col=False prevents pandas from treating the first column as an index
# (the trailing comma on each data row would otherwise cause a 1-column shift).
# encoding='utf-8-sig' strips the BOM from the first column name.
who = pd.read_csv(who_file, skiprows=6, encoding='utf-8-sig', index_col=False)

# The aggregated rows use Sex="All" and Age group code="Age_all"
who_clean = who[
    (who["Sex"] == "All") &
    (who["Age group code"] == "Age_all")
].copy()

who_clean = who_clean[[
    "Country Name",
    "Country Code",
    "Year",
    "Age-standardized death rate per 100 000 standard population",
    "Death rate per 100 000 population"
]]

who_clean = who_clean.rename(columns={
    "Country Name": "country",
    "Country Code": "country_code",
    "Age-standardized death rate per 100 000 standard population": "suicide_rate_age_standardized",
    "Death rate per 100 000 population": "suicide_rate_crude"
})

who_clean["Year"] = pd.to_numeric(who_clean["Year"], errors="coerce")
who_clean["suicide_rate_age_standardized"] = pd.to_numeric(
    who_clean["suicide_rate_age_standardized"], errors="coerce"
)
who_clean["suicide_rate_crude"] = pd.to_numeric(
    who_clean["suicide_rate_crude"], errors="coerce"
)

who_clean = who_clean[(who_clean["Year"] >= 2000) & (who_clean["Year"] <= 2020)]

who_clean.to_csv("who_suicide_clean.csv", index=False)
print("\nWHO cleaned file saved as who_suicide_clean.csv")
print(who_clean.head())


# -----------------------------
# STEP 4: MERGE BOTH DATASETS
# -----------------------------
merged = pd.merge(
    who_clean,
    wb_final,
    on=["country", "country_code", "Year"],
    how="inner"
)

merged = merged.dropna(subset=[
    "suicide_rate_age_standardized",
    "unemployment",
    "gdp_per_capita"
])

merged.to_csv("suicide_socioeconomic_merged.csv", index=False)
print("\nMerged dataset saved as suicide_socioeconomic_merged.csv")
print(merged.head())
print("\nShape:", merged.shape)
