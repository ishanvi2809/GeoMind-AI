import ee
import folium
import os

# 1. INITIALIZE EARTH ENGINE
PROJECT_ID = "universal-ion-515011-p6"
ee.Initialize(project=PROJECT_ID)
print("Earth Engine initialized!")

# 2. DEFINE DELHI STUDY AREA (GAUL 2025)
delhi_aoi = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
    .geometry()
)

START_DATE = "2024-05-01"
END_DATE = "2024-06-01"

# 3. LOAD SENTINEL-2
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(delhi_aoi)
    .filterDate(START_DATE, END_DATE)
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
)

count = collection.size().getInfo()
print("Images found:", count)
if count == 0:
    raise ValueError("No images found for the specified date range and cloud threshold.")

# 4. CLOUD MASKING
def mask_clouds(image):
    scl = image.select("SCL")
    mask = (
        scl.neq(1)      # Saturated / defective
        .And(scl.neq(3))  # Cloud shadows
        .And(scl.neq(8))  # Cloud medium probability
        .And(scl.neq(9))  # Cloud high probability
        .And(scl.neq(10)) # Thin cirrus
        .And(scl.neq(11)) # Snow / ice
    )
    return image.updateMask(mask)

clean_collection = collection.map(mask_clouds)

# 5. MEDIAN COMPOSITE
composite = clean_collection.median().clip(delhi_aoi)

# 6. CALCULATE NDVI
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

# 7. CREATE FOLIUM MAP
Map = folium.Map(location=[28.61, 77.20], zoom_start=10, tiles="OpenStreetMap")

true_color_vis = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000}
true_color_map = composite.getMapId(true_color_vis)
folium.TileLayer(
    tiles=true_color_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Delhi Satellite Imagery",
    overlay=True,
    control=True,
).add_to(Map)

ndvi_vis = {
    "min": -0.2,
    "max": 0.8,
    "palette": ["8c510a", "dfc27d", "f6e8c3", "80cdc1", "018571"],
}
ndvi_map = ndvi.getMapId(ndvi_vis)
folium.TileLayer(
    tiles=ndvi_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="NDVI May 2024",
    overlay=True,
    control=True,
).add_to(Map)

# 8. ADD MAP CONTROLS & EXPORT
folium.LayerControl(collapsed=False).add_to(Map)

os.makedirs("reports", exist_ok=True)
output_path = "reports/delhi_ndvi_2024.html"
Map.save(output_path)
print(f"NDVI map generated successfully! Saved: {output_path}")
