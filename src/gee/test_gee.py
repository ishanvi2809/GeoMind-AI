import ee

# Replace this with your registered Google Cloud Project ID
PROJECT_ID = "universal-ion-515011-p6"

# Initialize Earth Engine
ee.Initialize(project=PROJECT_ID)

print("Google Earth Engine connected successfully!")

# Temporary Delhi study-area bounding box
delhi_aoi = ee.Geometry.Rectangle([
    76.84, 28.40,
    77.35, 28.88
])

# Retrieve Sentinel-2 satellite imagery
sentinel = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(delhi_aoi)
    .filterDate("2024-05-01", "2024-06-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
)

# Check available imagery
image_count = sentinel.size().getInfo()

print("Delhi satellite images available:", image_count)

if image_count > 0:
    print("First image date:",
          ee.Date(
              sentinel.first().get("system:time_start")
          ).format("YYYY-MM-dd").getInfo())