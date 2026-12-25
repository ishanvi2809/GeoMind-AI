
import ee
import folium
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. INITIALIZE EARTH ENGINE
# ==========================================

PROJECT_ID = "universal-ion-515011-p6"

ee.Initialize(project=PROJECT_ID)

print("Earth Engine initialized successfully!")

# ==========================================
# 2. LOAD DELHI ADMINISTRATIVE BOUNDARY
# ==========================================

delhi_boundary = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL0_NAME", "India"))
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
)

boundary_count = delhi_boundary.size().getInfo()

if boundary_count == 0:
    raise ValueError("Delhi administrative boundary not found!")

delhi_aoi = delhi_boundary.geometry()

print("Delhi administrative boundary loaded!")

# ==========================================
# 3. PROJECT CONFIGURATION
# ==========================================

YEARS = list(range(2020, 2026))

START_MONTH = 5
END_MONTH = 6

print("Analysis years:", YEARS)
print("Observation period: May 1 - May 31")

# ==========================================
# 4. CLOUD MASKING FUNCTION
# ==========================================

def mask_clouds(image):

    scl = image.select("SCL")

    mask = (
        scl.neq(0)       # No data
        .And(scl.neq(1)) # Saturated / defective
        .And(scl.neq(3)) # Cloud shadow
        .And(scl.neq(8)) # Medium probability cloud
        .And(scl.neq(9)) # High probability cloud
        .And(scl.neq(10)) # Cirrus
        .And(scl.neq(11)) # Snow / ice
    )

    return image.updateMask(mask)


# ==========================================
# 5. CREATE INTERACTIVE MAP
# ==========================================

Map = folium.Map(
    location=[28.61, 77.20],
    zoom_start=10,
    tiles="OpenStreetMap"
)

# Add Delhi boundary
folium.GeoJson(
    delhi_boundary.geometry().getInfo(),
    name="Delhi Administrative Boundary",
    style_function=lambda feature: {
        "color": "red",
        "weight": 2,
        "fillOpacity": 0
    }
).add_to(Map)


# ==========================================
# 6. PROCESS EACH YEAR
# ==========================================

results = []
annual_images = {}

for year in YEARS:

    print("\n" + "=" * 40)
    print(f"PROCESSING YEAR: {year}")
    print("=" * 40)

    start_date = f"{year}-05-01"
    end_date = f"{year}-06-01"

    # Load Sentinel-2
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(delhi_aoi)
        .filterDate(start_date, end_date)
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE", 30
            )
        )
        .map(mask_clouds)
    )

    image_count = collection.size().getInfo()

    print("Images available:", image_count)

    if image_count == 0:
        print(f"Skipping {year}: No images available.")
        continue

    # Calculate NDVI for every image
    ndvi_collection = collection.map(
        lambda image: (
            image.normalizedDifference(["B8", "B4"])
            .rename("NDVI")
            .copyProperties(
                image,
                ["system:time_start"]
            )
        )
    )

    # Annual median NDVI composite
    annual_ndvi = (
        ndvi_collection
        .median()
        .clip(delhi_aoi)
    )

    annual_images[year] = annual_ndvi

    # Calculate mean NDVI across Delhi
    statistics = annual_ndvi.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=delhi_aoi,
        scale=100,
        maxPixels=1e10,
        tileScale=4
    ).getInfo()

    mean_ndvi = statistics.get("NDVI")

    if mean_ndvi is None:
        print(f"Skipping {year}: NDVI statistics unavailable.")
        continue

    print("Mean NDVI:", round(mean_ndvi, 4))

    results.append({
        "Year": year,
        "Image_Count": image_count,
        "Mean_NDVI": mean_ndvi
    })

    # Add annual map layer
    visualization = {
        "min": -0.2,
        "max": 0.8,
        "palette": [
            "8c510a",
            "dfc27d",
            "f6e8c3",
            "80cdc1",
            "018571"
        ]
    }

    map_id = annual_ndvi.getMapId(visualization)

    folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine",
        name=f"NDVI {year}",
        overlay=True,
        control=True,
        show=(year == 2025)
    ).add_to(Map)


# ==========================================
# 7. CREATE DATAFRAME
# ==========================================

if not results:
    raise ValueError("No annual NDVI results were generated!")

df = pd.DataFrame(results)

# Change relative to baseline year 2020
baseline = df.loc[
    df["Year"] == 2020, "Mean_NDVI"
]

if not baseline.empty:
    baseline_value = baseline.iloc[0]

    df["NDVI_Change_From_2020"] = (
        df["Mean_NDVI"] - baseline_value
    )

else:
    df["NDVI_Change_From_2020"] = None

# ==========================================
# 8. EXPORT CSV
# ==========================================

os.makedirs("reports", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

csv_path = (
    "data/processed/"
    "annual_ndvi_2020_2025.csv"
)

df.to_csv(csv_path, index=False)

# ==========================================
# 9. GENERATE ANNUAL NDVI CHART
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    df["Year"],
    df["Mean_NDVI"],
    marker="o",
    linewidth=2
)

plt.title("Delhi Annual Mean NDVI (2020-2025)")
plt.xlabel("Year")
plt.ylabel("Mean NDVI")

plt.xticks(YEARS)
plt.grid(True, alpha=0.3)

plt.tight_layout()

chart_path = (
    "reports/delhi_annual_ndvi_2020_2025.png"
)

plt.savefig(chart_path, dpi=300)
plt.close()

# ==========================================
# 10. EXPORT INTERACTIVE MAP
# ==========================================

folium.LayerControl(
    collapsed=False
).add_to(Map)

map_path = (
    "reports/"
    "delhi_vegetation_change_2020_2025.html"
)

Map.save(map_path)

# ==========================================
# 11. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 50)
print("VEGETATION ANALYSIS COMPLETED")
print("=" * 50)

print(df.to_string(index=False))

print("\nFILES GENERATED:")
print("1.", csv_path)
print("2.", map_path)
print("3.", chart_path)

print("\nAll available years processed successfully!")
