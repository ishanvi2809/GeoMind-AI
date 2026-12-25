
import ee
import folium
import pandas as pd
import numpy as np

from sklearn.cluster import DBSCAN
from pathlib import Path
from folium.plugins import Fullscreen, MousePosition

# CONFIGURATION

PROJECT_ID = "universal-ion-515011-p6"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

GRID_PATH = DATA / "vegetation_loss_grid_2020_2025.csv"
SUMMARY_PATH = DATA / "vegetation_hotspot_summary_2020_2025.csv"
MAP_PATH = REPORTS / "delhi_vegetation_hotspots_2020_2025.html"

MIN_LOSS_AREA = 0.15
EPS_METRES = 1600
MIN_SAMPLES = 3
EARTH_RADIUS = 6371000

# INITIALIZE EARTH ENGINE

ee.Initialize(project=PROJECT_ID)

boundary = (
    ee.FeatureCollection("FAO/GAUL/2025/level1")
    .filter(ee.Filter.eq("GAUL0_NAME", "India"))
    .filter(ee.Filter.eq("GAUL1_NAME", "Delhi"))
)

delhi_aoi = boundary.geometry()

print("Earth Engine connected!")

# LOAD EXISTING GRID

if not GRID_PATH.exists():
    raise FileNotFoundError("Existing vegetation grid CSV not found!")

df = pd.read_csv(GRID_PATH)

df["Loss_Percentage"] = (
    df["Loss_Area_km2"] / df["Valid_Area_km2"] * 100
)

print("Grid cells loaded:", len(df))

# DBSCAN CLUSTERING

def run_clustering(threshold, distance):

    cells = df[df["Loss_Area_km2"] >= threshold].copy()

    if len(cells) >= MIN_SAMPLES:

        coordinates = np.radians(
            cells[["Latitude", "Longitude"]].to_numpy()
        )

        cells["Cluster_ID"] = DBSCAN(
            eps=distance / EARTH_RADIUS,
            min_samples=MIN_SAMPLES,
            metric="haversine",
            algorithm="ball_tree"
        ).fit_predict(coordinates)

    else:
        cells["Cluster_ID"] = -1

    return cells


# PARAMETER SENSITIVITY

results = []

for threshold in [0.02, 0.05, 0.10, 0.15, 0.20]:

    for distance in [1100, 1600, 2200]:

        test = run_clustering(threshold, distance)
        clustered = test[test["Cluster_ID"] >= 0]

        areas = clustered.groupby(
            "Cluster_ID"
        )["Loss_Area_km2"].sum()

        total = areas.sum()

        results.append({
            "Minimum_Loss_km2": threshold,
            "Epsilon_Metres": distance,
            "Candidate_Cells": len(test),
            "Cluster_Count": len(areas),
            "Clustered_Cells": len(clustered),
            "Noise_Cells": len(test) - len(clustered),
            "Clustered_Loss_km2": total,
            "Largest_Cluster_Share_pct": (
                areas.max() / total * 100
                if total > 0 else 0
            )
        })

pd.DataFrame(results).to_csv(
    DATA / "hotspot_parameter_sensitivity.csv",
    index=False
)

# FINAL CLUSTERS

candidates = run_clustering(
    MIN_LOSS_AREA, EPS_METRES
)

hotspots = candidates[
    candidates["Cluster_ID"] >= 0
].copy()

noise = candidates[
    candidates["Cluster_ID"] == -1
].copy()

df["Is_Candidate"] = (
    df["Loss_Area_km2"] >= MIN_LOSS_AREA
)

df["Cluster_ID"] = (
    candidates["Cluster_ID"]
    .reindex(df.index)
    .fillna(-2)
    .astype(int)
)

summary = (
    hotspots.groupby("Cluster_ID")
    .agg(
        Grid_Cells=("Cluster_ID", "count"),
        Total_Loss_Area_km2=("Loss_Area_km2", "sum"),
        Average_Loss_Area_km2=("Loss_Area_km2", "mean"),
        Total_Valid_Area_km2=("Valid_Area_km2", "sum"),
        Centroid_Latitude=("Latitude", "mean"),
        Centroid_Longitude=("Longitude", "mean")
    )
    .reset_index()
    .sort_values("Total_Loss_Area_km2", ascending=False)
    .reset_index(drop=True)
)

summary["Loss_Percentage"] = (
    summary["Total_Loss_Area_km2"]
    / summary["Total_Valid_Area_km2"] * 100
)

summary.insert(
    0, "Hotspot_Rank", range(1, len(summary) + 1)
)

for table in [df, summary]:

    table["Candidate_Threshold_km2"] = MIN_LOSS_AREA
    table["DBSCAN_Epsilon_Metres"] = EPS_METRES
    table["DBSCAN_Min_Samples"] = MIN_SAMPLES

# SATELLITE BASEMAP

def mask_clouds(image):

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
    .map(mask_clouds)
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
    tiles=None,
    prefer_canvas=True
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

boundary_layer = folium.GeoJson(
    delhi_aoi.getInfo(),
    name="Delhi Boundary",
    style_function=lambda feature: {
        "color": "#ffffff",
        "weight": 2,
        "fillOpacity": 0
    }
).add_to(Map)

Map.fit_bounds(boundary_layer.get_bounds())

# MAP LAYERS

loss_layer = folium.FeatureGroup(
    name="All Vegetation Loss Cells",
    show=False
)

cluster_layer = folium.FeatureGroup(
    name="DBSCAN Hotspot Clusters",
    show=True
)

noise_layer = folium.FeatureGroup(
    name="Isolated High-Loss Cells",
    show=True
)

centre_layer = folium.FeatureGroup(
    name="Hotspot Centres",
    show=True
)

colors = [
    "#ff3333", "#38bdf8", "#d946ef",
    "#22c55e", "#fb923c", "#facc15",
    "#f472b6", "#2dd4bf", "#818cf8",
    "#a3e635", "#f87171", "#c084fc"
]

# ALL LOSS CELLS

for _, cell in df.iterrows():

    if cell["Loss_Area_km2"] <= 0:
        continue

    folium.CircleMarker(
        location=[cell["Latitude"], cell["Longitude"]],
        radius=3,
        color="orange",
        fill=True,
        fill_opacity=0.5,
        weight=0,
        tooltip=f"Loss: {cell['Loss_Area_km2']:.4f} km²"
    ).add_to(loss_layer)

# CLUSTERED CELLS

for _, cell in hotspots.iterrows():

    cluster_id = int(cell["Cluster_ID"])
    color = colors[cluster_id % len(colors)]

    folium.CircleMarker(
        location=[cell["Latitude"], cell["Longitude"]],
        radius=5,
        color="white",
        weight=1,
        fill=True,
        fill_color=color,
        fill_opacity=0.8,
        tooltip=(
            f"Cluster {cluster_id} | "
            f"Loss: {cell['Loss_Area_km2']:.3f} km²"
        ),
        popup=(
            f"Grid ID: {int(cell['Grid_ID'])}<br>"
            f"Loss: {cell['Loss_Area_km2']:.4f} km²<br>"
            f"Loss percentage: {cell['Loss_Percentage']:.2f}%"
        )
    ).add_to(cluster_layer)

# ISOLATED CELLS

for _, cell in noise.iterrows():

    folium.CircleMarker(
        location=[cell["Latitude"], cell["Longitude"]],
        radius=4,
        color="white",
        weight=1,
        fill=True,
        fill_color="gray",
        fill_opacity=0.8,
        tooltip=f"Isolated loss: {cell['Loss_Area_km2']:.3f} km²"
    ).add_to(noise_layer)

# HOTSPOT CENTRES

for _, hotspot in summary.iterrows():

    rank = int(hotspot["Hotspot_Rank"])

    folium.Marker(
        location=[
            hotspot["Centroid_Latitude"],
            hotspot["Centroid_Longitude"]
        ],
        tooltip=f"Hotspot Rank {rank}",
        popup=(
            f"<b>Hotspot {rank}</b><br>"
            f"Grid cells: {int(hotspot['Grid_Cells'])}<br>"
            f"Total loss: {hotspot['Total_Loss_Area_km2']:.3f} km²<br>"
            f"Loss percentage: {hotspot['Loss_Percentage']:.2f}%"
        ),
        icon=folium.Icon(
            color="red",
            icon="info-sign"
        )
    ).add_to(centre_layer)

for layer in [
    loss_layer,
    cluster_layer,
    noise_layer,
    centre_layer
]:
    layer.add_to(Map)

# LEGEND

legend = f"""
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
Vegetation Loss Hotspots<br>
May 2020 vs May 2025
<hr>
<b>Hotspot clusters:</b> {len(summary)}<br>
<b>Candidate cells:</b> {len(candidates)}<br>
<b>Clustered loss:</b>
{hotspots["Loss_Area_km2"].sum():.2f} km²
<hr>
Coloured circles: Hotspot clusters<br>
Gray circles: Isolated cells<br>
Red pins: Hotspot centres
<hr>
NDVI threshold: -0.10<br>
Grid size: 1 km<br>
Minimum loss: 0.15 km²<br>
DBSCAN distance: 1600 m
<hr>
NDVI loss is not confirmed deforestation.
</div>
"""

Map.get_root().html.add_child(folium.Element(legend))

Fullscreen().add_to(Map)
MousePosition().add_to(Map)

folium.LayerControl(collapsed=False).add_to(Map)

# EXPORT

df.to_csv(GRID_PATH, index=False)
summary.to_csv(SUMMARY_PATH, index=False)

Map.save(str(MAP_PATH))

print("\nHOTSPOT ANALYSIS COMPLETED!")
print("Hotspot clusters:", len(summary))
print("Clustered cells:", len(hotspots))
print("Isolated cells:", len(noise))
print(summary.round(4).to_string(index=False))
print("\nMap saved:", MAP_PATH)
