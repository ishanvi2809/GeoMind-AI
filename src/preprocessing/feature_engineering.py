
import ee
import pandas as pd
import numpy as np

from pathlib import Path

# 1. CONFIGURATION

PROJECT_ID = "universal-ion-515011-p6"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"

OUTPUT_PATH = DATA / "delhi_ml_features_2020_2025.csv"
PREDICTOR_PATH = DATA / "ml_predictor_columns.csv"

CRS = "EPSG:32643"
GRID_SIZE = 1000

PIXEL_LOSS_THRESHOLD = 0.10
MIN_VALID_COVERAGE = 0.80

CANDIDATE_THRESHOLDS = [5, 10, 15, 20]

YEARS = list(range(2020, 2026))
HISTORICAL_YEARS = list(range(2020, 2025))

# 2. LOAD EXISTING FEATURE DATASET

if not OUTPUT_PATH.exists():
    raise FileNotFoundError(
        "Existing ML feature dataset not found!"
    )

df = pd.read_csv(OUTPUT_PATH)

print("Existing feature dataset loaded!")
print("Grid cells:", len(df))
print("Existing columns:", len(df.columns))

required = [
    "Latitude",
    "Longitude",
    "NDVI_2024",
    "NDVI_2025"
]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# 3. INITIALIZE EARTH ENGINE

ee.Initialize(project=PROJECT_ID)

print("Earth Engine connected!")

boundary = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL0_NAME", "India"))
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
)

if boundary.size().getInfo() == 0:
    raise ValueError("Delhi boundary not found!")

delhi_aoi = boundary.geometry()

print("Delhi boundary loaded!")

# 4. SENTINEL-2 CLOUD MASKING

def mask_clouds(image):

    scl = image.select("SCL")
    mask = scl.neq(0)

    for value in [1, 3, 8, 9, 10, 11]:
        mask = mask.And(scl.neq(value))

    return image.updateMask(mask)


# 5. GENERATE ANNUAL NDVI

def generate_ndvi(year):

    collection = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(delhi_aoi)
        .filterDate(
            f"{year}-05-01",
            f"{year}-06-01"
        )
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE", 30
            )
        )
        .map(mask_clouds)
    )

    count = collection.size().getInfo()

    print(f"{year} Sentinel-2 images:", count)

    if count == 0:
        raise ValueError(
            f"No imagery found for {year}"
        )

    ndvi = collection.map(
        lambda image: image.normalizedDifference(
            ["B8", "B4"]
        ).rename("NDVI")
    )

    return ndvi.median().clip(delhi_aoi)


ndvi_2024 = generate_ndvi(2024)
ndvi_2025 = generate_ndvi(2025)

# 6. PIXEL-LEVEL CHANGE DETECTION

common_mask = (
    ndvi_2024.mask()
    .And(ndvi_2025.mask())
)

ndvi_change = (
    ndvi_2025
    .subtract(ndvi_2024)
    .updateMask(common_mask)
    .rename("NDVI_Change")
)

loss = ndvi_change.lte(
    -PIXEL_LOSS_THRESHOLD
)

gain = ndvi_change.gte(
    PIXEL_LOSS_THRESHOLD
)

stable = ndvi_change.abs().lt(
    PIXEL_LOSS_THRESHOLD
)

pixel_area = ee.Image.pixelArea().divide(1e6)

# Multiplication retains zero-loss pixels
# rather than masking them out.

loss_area = (
    pixel_area.multiply(loss)
    .rename("Loss_Area_2024_2025_km2")
)

gain_area = (
    pixel_area.multiply(gain)
    .rename("Gain_Area_2024_2025_km2")
)

stable_area = (
    pixel_area.multiply(stable)
    .rename("Stable_Area_2024_2025_km2")
)

valid_area = (
    pixel_area.updateMask(common_mask)
    .rename("Valid_Area_2024_2025_km2")
)

total_area = (
    pixel_area.clip(delhi_aoi)
    .rename("Grid_Area_Within_Delhi_km2")
)

area_image = ee.Image.cat([
    loss_area,
    gain_area,
    stable_area,
    valid_area,
    total_area
])

print("Pixel-level change rasters generated!")

# 7. RECREATE EXISTING 1 KM GRID

projection = (
    ee.Projection(CRS)
    .atScale(GRID_SIZE)
)

grid = delhi_aoi.coveringGrid(projection)


def add_coordinates(feature):

    centroid = feature.geometry().centroid(
        1, ee.Projection("EPSG:4326")
    )

    coordinates = centroid.coordinates()

    return feature.set({
        "Longitude": coordinates.get(0),
        "Latitude": coordinates.get(1)
    })


grid = grid.map(add_coordinates)

print("Grid cells generated:", grid.size().getInfo())

# 8. EXTRACT GRID-LEVEL LOSS STATISTICS

print("\nExtracting 2024-2025 loss statistics...")
print("This may take several minutes.")

statistics = area_image.reduceRegions(
    collection=grid,
    reducer=ee.Reducer.sum(),
    scale=10,
    crs=CRS,
    tileScale=8
)

statistics = statistics.map(
    lambda feature: ee.Feature(
        None, feature.toDictionary()
    )
)

raw = statistics.getInfo()

loss_df = pd.DataFrame([
    feature["properties"]
    for feature in raw["features"]
])

print("Grid statistics retrieved:", len(loss_df))

# 9. MERGE WITH EXISTING DATASET

area_columns = [
    "Loss_Area_2024_2025_km2",
    "Gain_Area_2024_2025_km2",
    "Stable_Area_2024_2025_km2",
    "Valid_Area_2024_2025_km2",
    "Grid_Area_Within_Delhi_km2"
]

# Allow the script to be rerun safely.

df = df.drop(
    columns=area_columns,
    errors="ignore"
)

for table in [df, loss_df]:

    table["Lat_Key"] = (
        table["Latitude"].round(4)
    )

    table["Lon_Key"] = (
        table["Longitude"].round(4)
    )

loss_df = loss_df[
    ["Lat_Key", "Lon_Key"] + area_columns
]

df = df.merge(
    loss_df,
    on=["Lat_Key", "Lon_Key"],
    how="left",
    validate="one_to_one",
    indicator=True
)

matched = (df["_merge"] == "both").sum()

print("Matched grid cells:", matched)
print("Unmatched grid cells:", len(df) - matched)

if matched != len(df):
    raise ValueError(
        "Grid mismatch detected. Dataset not overwritten."
    )

df = df.drop(
    columns=["Lat_Key", "Lon_Key", "_merge"]
)

# 10. VALID OBSERVATION COVERAGE

df["Valid_Coverage_2024_2025"] = (
    df["Valid_Area_2024_2025_km2"]
    / df["Grid_Area_Within_Delhi_km2"]
    .replace(0, np.nan)
)

df["Classification_Valid"] = (
    df["Valid_Coverage_2024_2025"]
    >= MIN_VALID_COVERAGE
) & (
    df["Valid_Area_2024_2025_km2"] > 0
)

# 11. CALCULATE LOCALIZED LOSS PERCENTAGES

valid_denominator = (
    df["Valid_Area_2024_2025_km2"]
    .replace(0, np.nan)
)

df["Loss_Percentage_2024_2025"] = (
    df["Loss_Area_2024_2025_km2"]
    / valid_denominator * 100
)

df["Gain_Percentage_2024_2025"] = (
    df["Gain_Area_2024_2025_km2"]
    / valid_denominator * 100
)

df["Stable_Percentage_2024_2025"] = (
    df["Stable_Area_2024_2025_km2"]
    / valid_denominator * 100
)

# 12. VERIFY AREA CONSISTENCY

classified_area = (
    df["Loss_Area_2024_2025_km2"]
    + df["Gain_Area_2024_2025_km2"]
    + df["Stable_Area_2024_2025_km2"]
)

area_error = (
    classified_area
    - df["Valid_Area_2024_2025_km2"]
).abs()

print(
    "Maximum area consistency error:",
    area_error.max()
)

if (area_error > 0.0001).any():
    raise ValueError(
        "Area consistency check failed!"
    )

# 13. HISTORICAL ML PREDICTORS

predictors = [
    f"{variable}_{year}"
    for variable in ["NDVI", "NDBI", "LST"]
    for year in HISTORICAL_YEARS
]

predictors += [
    f"{variable}_Historical_{stat}"
    for variable in ["NDVI", "NDBI", "LST"]
    for stat in ["Mean", "StdDev", "Trend"]
]

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

predictor_ready = (
    df[predictors].notna().all(axis=1)
)

# 14. RETAIN REGRESSION TARGET

df["NDVI_Change_2024_2025"] = (
    df["NDVI_2025"] - df["NDVI_2024"]
)

df["ML_Ready"] = (
    predictor_ready
    & df["NDVI_Change_2024_2025"].notna()
).astype(int)

# Preserve the original classification
# target for methodological comparison.

df["Target_Original_Mean_NDVI_Decline"] = (
    np.where(
        df["NDVI_Change_2024_2025"].notna(),
        (
            df["NDVI_Change_2024_2025"] <= -0.10
        ).astype(int),
        np.nan
    )
)

df = df.drop(
    columns=["Target_Vegetation_Decline"],
    errors="ignore"
)

# 15. SPATIAL BLOCKS

lat_block = np.floor(
    df["Latitude"] * 111.32 / 5
).astype(int)

lon_block = np.floor(
    df["Longitude"]
    * 111.32
    * np.cos(np.radians(28.65))
    / 5
).astype(int)

df["Spatial_Block"] = (
    lat_block.astype(str)
    + "_"
    + lon_block.astype(str)
)

# 16. CLASSIFICATION TARGET SENSITIVITY

eligible = (
    predictor_ready
    & df["Classification_Valid"]
    & df["Loss_Percentage_2024_2025"].notna()
)

df["Classification_Ready"] = eligible.astype(int)

results = []

for threshold in CANDIDATE_THRESHOLDS:

    target_name = f"Target_Loss_{threshold}pct"

    df[target_name] = np.where(
        eligible,
        (
            df["Loss_Percentage_2024_2025"]
            >= threshold
        ).astype(int),
        np.nan
    )

    positive = df[df[target_name] == 1]
    negative = df[df[target_name] == 0]

    positive_count = len(positive)
    negative_count = len(negative)

    total = positive_count + negative_count

    results.append({
        "Loss_Threshold_pct": threshold,
        "Eligible_Cells": total,
        "Positive_Cells": positive_count,
        "Negative_Cells": negative_count,
        "Positive_Percentage": (
            positive_count / total * 100
            if total else np.nan
        ),
        "Positive_Spatial_Blocks": (
            positive["Spatial_Block"].nunique()
        ),
        "Negative_Spatial_Blocks": (
            negative["Spatial_Block"].nunique()
        ),
        "Majority_Baseline_Accuracy_pct": (
            max(positive_count, negative_count)
            / total * 100
            if total else np.nan
        )
    })

sensitivity = pd.DataFrame(results)

# 17. DATA QUALITY

quality = pd.DataFrame({
    "Feature": df.columns,
    "Missing_Values": df.isna().sum().values,
    "Missing_Percentage": (
        df.isna().mean().values * 100
    )
})

# 18. BACKUP ORIGINAL DATASET

backup_path = (
    DATA / "delhi_ml_features_original.csv"
)

if not backup_path.exists():

    original = pd.read_csv(OUTPUT_PATH)

    original.to_csv(
        backup_path,
        index=False
    )

    print("Original dataset backed up!")

# 19. EXPORT UPDATED DATASET

df.to_csv(
    OUTPUT_PATH,
    index=False
)

sensitivity.to_csv(
    DATA / "classification_target_sensitivity.csv",
    index=False
)

quality.to_csv(
    DATA / "ml_data_quality.csv",
    index=False
)

pd.DataFrame({
    "Feature": predictors
}).to_csv(
    PREDICTOR_PATH,
    index=False
)

# 20. DISPLAY FINAL RESULTS

print("\n" + "=" * 65)
print("GEOMIND AI - REVISED FEATURE ENGINEERING")
print("=" * 65)

print("Total grid cells:", len(df))
print("Total dataset columns:", len(df.columns))
print("Historical predictors:", len(predictors))
print("Regression-ready cells:", df["ML_Ready"].sum())

print(
    "Classification-ready cells:",
    df["Classification_Ready"].sum()
)

print(
    "Cells excluded from classification:",
    len(df) - df["Classification_Ready"].sum()
)

print(
    "\nTotal detected NDVI loss, 2024-2025:",
    round(
        df["Loss_Area_2024_2025_km2"].sum(),
        4
    ),
    "km2"
)

print("\nLOSS PERCENTAGE DISTRIBUTION:")

print(
    df.loc[
        eligible,
        "Loss_Percentage_2024_2025"
    ].describe(
        percentiles=[
            0.25, 0.50, 0.75,
            0.90, 0.95, 0.99
        ]
    ).round(4)
)

print("\nORIGINAL CLASSIFICATION TARGET:")

print(
    df["Target_Original_Mean_NDVI_Decline"]
    .value_counts(dropna=False)
)

print("\nREVISED TARGET SENSITIVITY:")

print(
    sensitivity.round(4).to_string(index=False)
)

print("\nFILES GENERATED:")

print(OUTPUT_PATH)
print(DATA / "classification_target_sensitivity.csv")
print(DATA / "ml_data_quality.csv")
print(PREDICTOR_PATH)
print(backup_path)

print("\nFEATURE ENGINEERING UPDATE COMPLETED!")
