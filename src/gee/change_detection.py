
import ee
import folium
import pandas as pd
import os

# ==========================================
# 1. INITIALIZE EARTH ENGINE
# ==========================================

PROJECT_ID = "universal-ion-515011-p6"
ee.Initialize(project=PROJECT_ID)

print("Earth Engine connected!")

# ==========================================
# 2. LOAD DELHI BOUNDARY
# ==========================================

boundary = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL0_NAME", "India"))
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
)

if boundary.size().getInfo() == 0:
    raise ValueError("Delhi boundary not found!")

delhi_aoi = boundary.geometry()

print("Delhi boundary loaded!")

# ==========================================
# 3. FIXED PROJECT CONFIGURATION
# ==========================================

BASELINE_YEAR = 2020
COMPARISON_YEAR = 2025

START_MONTH = 5
END_MONTH = 6

# NDVI change threshold
CHANGE_THRESHOLD = 0.10

# ==========================================
# 4. CLOUD MASKING
# ==========================================

def mask_clouds(image):

    scl = image.select("SCL")

    mask = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    return image.updateMask(mask)


# ==========================================
# 5. FUNCTION TO GENERATE ANNUAL NDVI
# ==========================================

def generate_ndvi(year):

    print(f"Retrieving imagery for {year}...")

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

    print(f"{year} images found:", count)

    if count == 0:
        raise ValueError(
            f"No satellite imagery available for {year}"
        )

    ndvi_collection = collection.map(
        lambda image: (
            image.normalizedDifference(["B8", "B4"])
            .rename("NDVI")
        )
    )

    annual_ndvi = (
        ndvi_collection
        .median()
        .clip(delhi_aoi)
    )

    return annual_ndvi


# ==========================================
# 6. GENERATE BOTH NDVI RASTERS
# ==========================================

ndvi_2020 = generate_ndvi(BASELINE_YEAR)
ndvi_2025 = generate_ndvi(COMPARISON_YEAR)

print("Both annual NDVI rasters generated!")

# ==========================================
# 7. PIXEL-LEVEL CHANGE DETECTION
# ==========================================

# Only compare pixels having valid observations
# in BOTH years.

common_mask = (
    ndvi_2020.mask()
    .And(ndvi_2025.mask())
)

ndvi_difference = (
    ndvi_2025
    .subtract(ndvi_2020)
    .rename("NDVI_Change")
    .updateMask(common_mask)
)

# Vegetation loss:
# NDVI decline of 0.10 or more

vegetation_loss = (
    ndvi_difference
    .lte(-CHANGE_THRESHOLD)
    .rename("Loss")
)

# Vegetation gain:
# NDVI increase of 0.10 or more

vegetation_gain = (
    ndvi_difference
    .gte(CHANGE_THRESHOLD)
    .rename("Gain")
)

# Stable:
# Absolute NDVI difference below 0.10

stable_vegetation = (
    ndvi_difference
    .abs()
    .lt(CHANGE_THRESHOLD)
    .rename("Stable")
)

print("Pixel-level change detection completed!")

# ==========================================
# 8. CALCULATE AREA STATISTICS
# ==========================================

pixel_area = (
    ee.Image.pixelArea()
    .divide(1e6)
    .rename("Area_km2")
)

loss_area = pixel_area.updateMask(
    vegetation_loss
)

gain_area = pixel_area.updateMask(
    vegetation_gain
)

stable_area = pixel_area.updateMask(
    stable_vegetation
)

def calculate_area(image):

    result = image.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=delhi_aoi,
        scale=10,
        maxPixels=1e10,
        tileScale=4
    ).getInfo()

    return result.get("Area_km2", 0) or 0


print("Calculating area statistics...")

loss_km2 = calculate_area(loss_area)
gain_km2 = calculate_area(gain_area)
stable_km2 = calculate_area(stable_area)

area_results = pd.DataFrame([
    {
        "Category": "Vegetation Loss",
        "Area_km2": loss_km2
    },
    {
        "Category": "Vegetation Gain",
        "Area_km2": gain_km2
    },
    {
        "Category": "Relatively Stable",
        "Area_km2": stable_km2
    }
])

# ==========================================
# 9. CREATE CLASSIFIED CHANGE MAP
# ==========================================

# Class 1 = Loss
# Class 2 = Stable
# Class 3 = Gain

change_class = (
    ee.Image.constant(2)
    .where(
        ndvi_difference.lte(-CHANGE_THRESHOLD), 1
    )
    .where(
        ndvi_difference.gte(CHANGE_THRESHOLD), 3
    )
    .rename("Change_Class")
    .updateMask(common_mask)
    .clip(delhi_aoi)
)

# ==========================================
# 10. CREATE INTERACTIVE MAP
# ==========================================

Map = folium.Map(
    location=[28.61, 77.20],
    zoom_start=10,
    tiles="OpenStreetMap"
)

# Add administrative boundary
folium.GeoJson(
    boundary.geometry().getInfo(),
    name="Delhi Boundary",
    style_function=lambda feature: {
        "color": "black",
        "weight": 2,
        "fillOpacity": 0
    }
).add_to(Map)

# NDVI difference layer
difference_vis = {
    "min": -0.3,
    "max": 0.3,
    "palette": [
        "b2182b",
        "ef8a62",
        "f7f7f7",
        "67a9cf",
        "2166ac"
    ]
}

difference_map = ndvi_difference.getMapId(
    difference_vis
)

folium.TileLayer(
    tiles=difference_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="NDVI Difference 2025 - 2020",
    overlay=True,
    control=True,
    show=False
).add_to(Map)

# Classified vegetation change layer
change_vis = {
    "min": 1,
    "max": 3,
    "palette": [
        "d73027",
        "f0f0f0",
        "1a9850"
    ]
}

change_map = change_class.getMapId(change_vis)

folium.TileLayer(
    tiles=change_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Vegetation Loss / Stable / Gain",
    overlay=True,
    control=True,
    show=True
).add_to(Map)

folium.LayerControl(
    collapsed=False
).add_to(Map)

# ==========================================
# 11. EXPORT OUTPUTS
# ==========================================

os.makedirs("reports", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Export area statistics
csv_path = (
    "data/processed/"
    "vegetation_change_area_2020_2025.csv"
)

area_results.to_csv(
    csv_path,
    index=False
)

# Export interactive map
map_path = (
    "reports/"
    "delhi_change_detection_2020_2025.html"
)

Map.save(map_path)

# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 50)
print("VEGETATION CHANGE DETECTION RESULTS")
print("=" * 50)

print(area_results.to_string(index=False))

print("\nTOTAL CLASSIFIED AREA:")
print(
    round(
        loss_km2 + gain_km2 + stable_km2,
        2
    ),
    "km2"
)

print("\nFILES GENERATED:")
print(csv_path)
print(map_path)

print("\nCHANGE DETECTION COMPLETED!")
