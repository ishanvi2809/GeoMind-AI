
import ee
import folium
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from folium.plugins import Fullscreen, MousePosition

# CONFIGURATION

PROJECT_ID = "universal-ion-515011-p6"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

DATA.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2020, 2026))
CRS = "EPSG:32643"

CSV_PATH = DATA / "annual_lst_2020_2025.csv"
CHART_PATH = REPORTS / "delhi_annual_lst_2020_2025.png"
MAP_PATH = REPORTS / "delhi_lst_2020_2025.html"

# INITIALIZE EARTH ENGINE

ee.Initialize(project=PROJECT_ID)

boundary = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL0_NAME", "India"))
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
)

if boundary.size().getInfo() == 0:
    raise ValueError("Delhi boundary not found!")

delhi_aoi = boundary.geometry()

print("Earth Engine connected!")

# SATELLITE BASEMAP

def mask_sentinel(image):

    scl = image.select("SCL")
    mask = scl.neq(0)

    for value in [1, 3, 8, 9, 10, 11]:
        mask = mask.And(scl.neq(value))

    return image.updateMask(mask)


satellite = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(delhi_aoi.buffer(40000))
    .filterDate("2025-04-01", "2025-07-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    .map(mask_sentinel)
    .select(["B4", "B3", "B2"])
    .median()
)

satellite_id = satellite.getMapId({
    "bands": ["B4", "B3", "B2"],
    "min": 0,
    "max": 3000,
    "gamma": 1.3
})

# CREATE MAP

Map = folium.Map(
    location=[28.65, 77.10],
    zoom_start=10,
    tiles=None
)

folium.TileLayer(
    tiles=satellite_id["tile_fetcher"].url_format,
    attr="Copernicus Sentinel-2 / Google Earth Engine",
    name="Satellite Basemap",
    overlay=False,
    show=True,
    max_zoom=19
).add_to(Map)

folium.TileLayer(
    "OpenStreetMap",
    name="Street Map (optional)",
    show=False
).add_to(Map)

folium.FeatureGroup(
    name="No Basemap",
    overlay=False,
    show=False
).add_to(Map)

# LANDSAT CLOUD MASKING AND TEMPERATURE

def prepare_lst(image):

    qa = image.select("QA_PIXEL")

    mask = qa.bitwiseAnd(1 << 0).eq(0)

    for bit in [1, 2, 3, 4, 5]:
        mask = mask.And(
            qa.bitwiseAnd(1 << bit).eq(0)
        )

    return (
        image.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("LST_Celsius")
        .updateMask(mask)
        .copyProperties(image, ["system:time_start"])
    )


def generate_lst(year):

    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        )
        .filterBounds(delhi_aoi)
        .filterDate(
            f"{year}-05-01",
            f"{year}-06-01"
        )
        .filter(
            ee.Filter.eq("PROCESSING_LEVEL", "L2SP")
        )
        .filter(
            ee.Filter.lt("CLOUD_COVER", 30)
        )
    )

    count = collection.size().getInfo()

    print(f"{year} Landsat images:", count)

    if count == 0:
        return None, 0

    return (
        collection.map(prepare_lst)
        .median()
        .clip(delhi_aoi)
    ), count


# CHECK EXISTING STATISTICS

cached = False

required_columns = [
    "Year",
    "Image_Count",
    "Mean_LST_C",
    "Minimum_LST_C",
    "Maximum_LST_C",
    "LST_StdDev_C"
]

if CSV_PATH.exists():

    df = pd.read_csv(CSV_PATH)

    cached = (
        all(c in df.columns for c in required_columns)
        and set(df["Year"]) == set(YEARS)
        and not df[required_columns].isna().any().any()
    )

if cached:
    print("Reusing existing annual LST statistics.")
else:
    print("Calculating annual LST statistics.")

# VISUALIZATION

lst_vis = {
    "min": 25,
    "max": 55,
    "palette": [
        "313695",
        "4575b4",
        "74add1",
        "abd9e9",
        "ffffbf",
        "fdae61",
        "f46d43",
        "d73027",
        "a50026"
    ]
}

change_vis = {
    "min": -10,
    "max": 10,
    "palette": [
        "2166ac",
        "67a9cf",
        "f7f7f7",
        "ef8a62",
        "b2182b"
    ]
}

# GENERATE ANNUAL LAYERS

annual_lst = {}
results = []
temperature_layers = []

for year in YEARS:

    lst, count = generate_lst(year)

    if lst is None:
        continue

    annual_lst[year] = lst

    if not cached:

        reducer = (
            ee.Reducer.mean()
            .combine(
                reducer2=ee.Reducer.minMax(),
                sharedInputs=True
            )
            .combine(
                reducer2=ee.Reducer.stdDev(),
                sharedInputs=True
            )
        )

        statistics = lst.reduceRegion(
            reducer=reducer,
            geometry=delhi_aoi,
            scale=100,
            crs=CRS,
            maxPixels=1e10,
            tileScale=4
        ).getInfo()

        if statistics.get("LST_Celsius_mean") is not None:

            results.append({
                "Year": year,
                "Image_Count": count,
                "Mean_LST_C": statistics.get("LST_Celsius_mean"),
                "Minimum_LST_C": statistics.get("LST_Celsius_min"),
                "Maximum_LST_C": statistics.get("LST_Celsius_max"),
                "LST_StdDev_C": statistics.get("LST_Celsius_stdDev")
            })

    map_id = lst.getMapId(lst_vis)

    layer = folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine / USGS Landsat",
        name=f"Surface Temperature {year}",
        overlay=True,
        control=True,
        opacity=0.75,
        show=(year == 2025)
    )

    layer.add_to(Map)
    temperature_layers.append(layer)

# TEMPERATURE CHANGE LAYER

if 2020 in annual_lst and 2025 in annual_lst:

    common_mask = (
        annual_lst[2020].mask()
        .And(annual_lst[2025].mask())
    )

    lst_change = (
        annual_lst[2025]
        .subtract(annual_lst[2020])
        .rename("LST_Change_C")
        .updateMask(common_mask)
    )

    change_id = lst_change.getMapId(change_vis)

    layer = folium.TileLayer(
        tiles=change_id["tile_fetcher"].url_format,
        attr="Google Earth Engine / USGS Landsat",
        name="Temperature Change 2025 - 2020",
        overlay=True,
        control=True,
        opacity=0.75,
        show=False
    )

    layer.add_to(Map)
    temperature_layers.append(layer)

# BOUNDARY

boundary_layer = folium.GeoJson(
    delhi_aoi.getInfo(),
    name="Delhi Boundary",
    style_function=lambda feature: {
        "color": "white",
        "weight": 2,
        "fillOpacity": 0
    }
).add_to(Map)

Map.fit_bounds(boundary_layer.get_bounds())

# EXPORT STATISTICS

if not cached:

    if not results:
        raise ValueError("No valid LST statistics generated!")

    df = pd.DataFrame(results)

    baseline = df.loc[
        df["Year"] == 2020,
        "Mean_LST_C"
    ]

    df["LST_Change_From_2020_C"] = (
        df["Mean_LST_C"] - baseline.iloc[0]
        if not baseline.empty else None
    )

    df.to_csv(CSV_PATH, index=False)

# TEMPERATURE TREND CHART

plt.figure(figsize=(10, 5))

plt.plot(
    df["Year"],
    df["Mean_LST_C"],
    marker="o",
    linewidth=2,
    color="#d73027"
)

plt.title("Delhi Mean Land Surface Temperature (May 2020-2025)")
plt.xlabel("Year")
plt.ylabel("Surface Temperature (°C)")
plt.xticks(YEARS)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CHART_PATH, dpi=300)
plt.close()

# LEGEND

legend = """
<div style="
position:fixed;
bottom:30px;
left:30px;
width:260px;
background:white;
border-radius:8px;
padding:15px;
z-index:9999;
font-size:13px;
color:black;
box-shadow:0 2px 8px #555;">
<b style="font-size:18px;">GeoMind AI</b><br>
Land Surface Temperature<br>
May 2020-2025
<hr>
<b>Annual temperature (°C)</b>
<div style="
height:15px;
margin-top:8px;
background:linear-gradient(
to right,#313695,#74add1,#ffffbf,#f46d43,#a50026);
"></div>
<div style="display:flex;justify-content:space-between;">
<span>25°C</span><span>40°C</span><span>55°C</span>
</div>
<hr>
<b>Temperature change (°C)</b>
<div style="
height:15px;
margin-top:8px;
background:linear-gradient(
to right,#2166ac,#f7f7f7,#b2182b);
"></div>
<div style="display:flex;justify-content:space-between;">
<span>-10°C</span><span>0°C</span><span>+10°C</span>
</div>
<hr>
Source: Landsat 8 and 9<br>
Surface temperature, not air temperature.
<hr>
<b>Analysis layer opacity</b><br>
<input id="analysisOpacity" type="range"
min="0" max="100" value="75" style="width:100%;">
<span id="opacityValue">75%</span>
</div>
"""

Map.get_root().html.add_child(
    folium.Element(legend)
)

# INTERACTIVE OPACITY CONTROL

layer_names = ", ".join(
    layer.get_name()
    for layer in temperature_layers
)

opacity_script = f"""
<script>
window.addEventListener("load", function() {{
    const layers = [{layer_names}];
    const slider = document.getElementById("analysisOpacity");

    slider.addEventListener("input", function() {{
        const opacity = Number(this.value) / 100;

        layers.forEach(function(layer) {{
            layer.setOpacity(opacity);
        }});

        document.getElementById("opacityValue").textContent =
            this.value + "%";
    }});
}});
</script>
"""

Map.get_root().html.add_child(
    folium.Element(opacity_script)
)

Fullscreen().add_to(Map)
MousePosition().add_to(Map)

folium.LayerControl(collapsed=False).add_to(Map)

Map.save(str(MAP_PATH))

# FINAL RESULTS

print("\nGEOMIND AI - LST ANALYSIS")
print(df.round(4).to_string(index=False))

print("\nFILES GENERATED:")
print(CSV_PATH)
print(CHART_PATH)
print(MAP_PATH)

print("\nLST ANALYSIS COMPLETED!")
