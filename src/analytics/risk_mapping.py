
import matplotlib

matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
import json

from pathlib import Path
from branca.colormap import LinearColormap
from folium.plugins import Fullscreen


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

DATA.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SENSITIVITY_RUNS = 1000
MIN_POSITIVE_SAMPLE = 30

WEIGHTS = {
    "Historical_Vegetation_Loss": 0.25,
    "Recent_Vegetation_Loss": 0.15,
    "Current_Thermal_Stress": 0.25,
    "Temperature_Increase": 0.20,
    "Built_Up_Index_Increase": 0.15
}

SOURCE_COLUMNS = {
    "Historical_Vegetation_Loss":
        "Vegetation_Loss_Percentage",

    "Recent_Vegetation_Loss":
        "Loss_Percentage_2024_2025",

    "Current_Thermal_Stress":
        "LST_2025",

    "Temperature_Increase":
        "LST_Change_C",

    "Built_Up_Index_Increase":
        "NDBI_Change"
}

RISK_LABELS = [
    "Very Low",
    "Low",
    "Moderate",
    "High",
    "Very High"
]

RISK_COLORS = {
    "Very Low": "#15803d",
    "Low": "#84cc16",
    "Moderate": "#eab308",
    "High": "#f97316",
    "Very High": "#dc2626",
    "Insufficient Data": "#9ca3af"
}

assert np.isclose(sum(WEIGHTS.values()), 1.0)


# ==================================================
# 2. LOAD DATASETS
# ==================================================

features = pd.read_csv(
    DATA / "delhi_ml_features_2020_2025.csv"
)

predictions = pd.read_csv(
    DATA / "ml_spatial_predictions.csv"
)

with open(
    DATA / "ml_model_summary.json",
    encoding="utf-8"
) as file:
    model_summary = json.load(file)

features = features.replace(
    [np.inf, -np.inf], np.nan
)

predictions = predictions.replace(
    [np.inf, -np.inf], np.nan
)

print("=" * 65)
print("GEOMIND AI - ENVIRONMENTAL RISK MAPPING")
print("=" * 65)

print("Feature grid cells:", len(features))
print("ML prediction cells:", len(predictions))


# ==================================================
# 3. VALIDATE COLUMNS
# ==================================================

required = list(SOURCE_COLUMNS.values()) + [
    "Latitude",
    "Longitude",
    "Valid_Area_km2",
    "Grid_Area_Within_Delhi_km2",
    "Classification_Valid"
]

ml_columns = [
    "Fitted_NDVI_Change",
    "Fitted_Classification_Score",
    "Fitted_Predicted_Class",
    "Held_Out_Prediction",
    "Held_Out_Classification_Score",
    "Held_Out_Predicted_Class",
    "Dataset_Split"
]

missing = [
    c for c in required
    if c not in features.columns
]

missing_ml = [
    c for c in ml_columns + [
        "Latitude", "Longitude"
    ]
    if c not in predictions.columns
]

if missing:
    raise ValueError(
        f"Missing feature columns: {missing}"
    )

if missing_ml:
    raise ValueError(
        f"Missing ML columns: {missing_ml}"
    )


# ==================================================
# 4. MERGE DATASETS
# ==================================================

for table in [features, predictions]:

    table["Lat_Key"] = table["Latitude"].round(4)
    table["Lon_Key"] = table["Longitude"].round(4)

features = features.drop(
    columns=ml_columns,
    errors="ignore"
)

df = features.merge(
    predictions[
        ["Lat_Key", "Lon_Key"] + ml_columns
    ],
    on=["Lat_Key", "Lon_Key"],
    how="left",
    validate="one_to_one",
    indicator=True
)

matched = int((df["_merge"] == "both").sum())

print("Matched ML cells:", matched)
print("Cells without ML estimates:", len(df) - matched)

df = df.drop(
    columns=["Lat_Key", "Lon_Key", "_merge"]
)

if matched != len(predictions):
    raise ValueError(
        "Some ML prediction records failed to match."
    )

if len(df) != len(features):
    raise ValueError("Grid count changed during merge.")


# ==================================================
# 5. DATA QUALITY
# ==================================================

coverage = (
    df["Classification_Valid"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

df["Historical_Valid_Coverage"] = (
    df["Valid_Area_km2"]
    / df["Grid_Area_Within_Delhi_km2"]
    .replace(0, np.nan)
)

valid_coordinates = (
    df["Latitude"].between(-90, 90)
    & df["Longitude"].between(-180, 180)
)

valid_percentages = (
    df["Vegetation_Loss_Percentage"]
    .between(0, 100.0001)
    & df["Loss_Percentage_2024_2025"]
    .between(0, 100.0001)
)

df["Risk_Data_Valid"] = (
    df[list(SOURCE_COLUMNS.values())]
    .notna().all(axis=1)
    & coverage
    & valid_coordinates
    & valid_percentages
    & (df["Historical_Valid_Coverage"] >= 0.80)
    & (df["Grid_Area_Within_Delhi_km2"] > 0)
)

valid = df["Risk_Data_Valid"]

print("Risk-ready cells:", int(valid.sum()))
print("Excluded cells:", int((~valid).sum()))

if valid.sum() == 0:
    raise ValueError("No valid environmental records.")


# ==================================================
# 6. PREPARE INDICATORS
# ==================================================

for indicator, source in SOURCE_COLUMNS.items():

    df[indicator] = df[source].astype(float)

# Cooling and declining NDBI do not contribute
# to positive-change stress.

for indicator in [
    "Temperature_Increase",
    "Built_Up_Index_Increase"
]:
    df[indicator] = df[indicator].clip(lower=0)


# ==================================================
# 7. CORRECTED ROBUST NORMALIZATION
# ==================================================

normalization_records = []

print("\nINDICATOR NORMALIZATION:")

for indicator, weight in WEIGHTS.items():

    values = df.loc[valid, indicator]

    positive = values[values > 0]

    positive_count = int(len(positive))

    score_column = f"{indicator}_Score"

    df[score_column] = np.nan

    lower = 0.0
    upper = 0.0

    if indicator == "Current_Thermal_Stress":

        lower = float(values.quantile(0.05))
        upper = float(values.quantile(0.95))

        method = "P05-P95 relative temperature"

        if upper <= lower:

            lower = float(values.min())
            upper = float(values.max())

            method = "Min-max fallback"

    elif indicator in [
        "Temperature_Increase",
        "Built_Up_Index_Increase"
    ]:

        if positive_count == 0:

            method = "No positive change"

        elif positive_count < MIN_POSITIVE_SAMPLE:

            upper = float(positive.max())

            method = "Positive maximum - sparse sample"

            print(
                f"WARNING: {indicator} has only "
                f"{positive_count} positive cells."
            )

        else:

            upper = float(positive.quantile(0.95))

            method = "Positive-only P95"

    else:

        # Vegetation-loss indicators retain
        # the original all-cell P95 reference.

        upper = float(values.quantile(0.95))

        method = "All-cell P95"

        if upper <= 0 and positive_count > 0:

            if positive_count < MIN_POSITIVE_SAMPLE:

                upper = float(positive.max())

                method = "Positive maximum fallback"

            else:

                upper = float(positive.quantile(0.95))

                method = "Positive-only P95 fallback"

    if upper > lower:

        df.loc[valid, score_column] = (
            (
                df.loc[valid, indicator] - lower
            ) / (upper - lower)
        ).clip(0, 1) * 100

    elif indicator == "Current_Thermal_Stress":

        # A constant temperature provides no
        # relative spatial differentiation.

        df.loc[valid, score_column] = 0.0

        method = "Constant temperature - no spatial contrast"

        print(
            "WARNING: No spatial temperature contrast."
        )

    elif positive_count == 0:

        df.loc[valid, score_column] = 0.0

        method = "No positive stress observations"

    else:

        raise ValueError(
            f"Unexpected normalization failure: {indicator}"
        )

    normalization_records.append({
        "Indicator": indicator,
        "Source_Column": SOURCE_COLUMNS[indicator],
        "Lower_Reference": lower,
        "Upper_Reference": upper,
        "Positive_Cells": positive_count,
        "Positive_Percentage":
            positive_count / len(values) * 100,
        "Normalization_Method": method,
        "Weight": weight
    })

    print(
        f"{indicator}: "
        f"lower={lower:.4f}, "
        f"upper={upper:.4f}, "
        f"method={method}"
    )

normalization = pd.DataFrame(
    normalization_records
)

normalization.to_csv(
    DATA / "risk_indicator_normalization.csv",
    index=False
)


# ==================================================
# 8. ENVIRONMENTAL STRESS INDEX
# ==================================================

score_columns = [
    f"{indicator}_Score"
    for indicator in WEIGHTS
]

weight_array = np.array(
    list(WEIGHTS.values())
)

score_matrix = df.loc[
    valid, score_columns
].to_numpy()

if not np.isfinite(score_matrix).all():
    raise ValueError("Non-finite normalized scores.")

if (
    (score_matrix < 0).any()
    or (score_matrix > 100).any()
):
    raise ValueError("Normalized scores outside 0-100.")

df["Environmental_Stress_Index"] = np.nan

df.loc[
    valid,
    "Environmental_Stress_Index"
] = score_matrix @ weight_array


def risk_category(score):

    if pd.isna(score):
        return "Insufficient Data"

    if score < 20:
        return "Very Low"

    if score < 40:
        return "Low"

    if score < 60:
        return "Moderate"

    if score < 80:
        return "High"

    return "Very High"


df["Environmental_Risk_Category"] = (
    df["Environmental_Stress_Index"]
    .apply(risk_category)
)

df["Environmental_Risk_Rank"] = (
    df["Environmental_Stress_Index"]
    .rank(
        ascending=False,
        method="min"
    )
)


# ==================================================
# 9. DOMINANT STRESS INDICATOR
# ==================================================

contribution_columns = []

for indicator, weight in WEIGHTS.items():

    column = f"{indicator}_Contribution"

    df[column] = (
        df[f"{indicator}_Score"] * weight
    )

    contribution_columns.append(column)

df["Dominant_Stress_Indicator"] = (
    "Insufficient Data"
)

df.loc[
    valid,
    "Dominant_Stress_Indicator"
] = (
    df.loc[valid, contribution_columns]
    .idxmax(axis=1)
    .str.replace(
        "_Contribution", "", regex=False
    )
)

df.loc[
    valid
    & (df["Environmental_Stress_Index"] == 0),
    "Dominant_Stress_Indicator"
] = "No Measured Stress"

contribution_sum = (
    df.loc[valid, contribution_columns]
    .sum(axis=1)
)

if not np.allclose(
    contribution_sum,
    df.loc[valid, "Environmental_Stress_Index"]
):
    raise ValueError("Contribution consistency error.")


# ==================================================
# 10. SEPARATE ML SUSCEPTIBILITY LAYERS
# ==================================================

df["ML_Susceptibility_Score"] = (
    df["Fitted_Classification_Score"] * 100
)

df["ML_Held_Out_Score"] = (
    df["Held_Out_Classification_Score"] * 100
)

df["ML_Score_Type"] = np.where(
    df["Fitted_Classification_Score"].notna(),
    "Historical fitted estimate",
    "Unavailable"
)

df["ML_Historical_Fitted_NDVI_Change"] = (
    df["Fitted_NDVI_Change"]
)

# These scores are not calibrated probabilities.
# They are excluded from the composite index.


# ==================================================
# 11. HISTORICAL HOTSPOTS
# ==================================================

if "Cluster_ID" in df.columns:

    df["Historical_Hotspot"] = (
        pd.to_numeric(
            df["Cluster_ID"],
            errors="coerce"
        ) >= 0
    )

elif "Is_Hotspot" in df.columns:

    df["Historical_Hotspot"] = (
        df["Is_Hotspot"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

else:

    raise ValueError(
        "Historical hotspot information unavailable."
    )

print(
    "\nHistorical hotspot cells:",
    int(df["Historical_Hotspot"].sum())
)


# ==================================================
# 12. WEIGHT SENSITIVITY ANALYSIS
# ==================================================

rng = np.random.default_rng(
    RANDOM_STATE
)

multipliers = rng.uniform(
    0.70,
    1.30,
    size=(
        SENSITIVITY_RUNS,
        len(WEIGHTS)
    )
)

alternative_weights = (
    multipliers * weight_array
)

alternative_weights /= (
    alternative_weights.sum(
        axis=1,
        keepdims=True
    )
)

alternative_scores = (
    score_matrix @ alternative_weights.T
)

base_scores = df.loc[
    valid,
    "Environmental_Stress_Index"
].to_numpy()

base_categories = np.digitize(
    base_scores,
    bins=[20, 40, 60, 80]
)

alternative_categories = np.digitize(
    alternative_scores,
    bins=[20, 40, 60, 80]
)

sensitivity_results = {
    "Sensitivity_Score_P05":
        np.percentile(
            alternative_scores, 5, axis=1
        ),

    "Sensitivity_Score_P95":
        np.percentile(
            alternative_scores, 95, axis=1
        ),

    "Risk_Category_Stability_pct":
        (
            alternative_categories
            == base_categories[:, None]
        ).mean(axis=1) * 100,

    "High_Priority_Stability_pct":
        (
            alternative_scores >= 60
        ).mean(axis=1) * 100
}

for column, values in sensitivity_results.items():

    df[column] = np.nan
    df.loc[valid, column] = values

print("\nSENSITIVITY ANALYSIS:")
print("Weight scenarios:", SENSITIVITY_RUNS)

print(
    "Mean category stability:",
    round(
        df["Risk_Category_Stability_pct"].mean(),
        2
    ),
    "%"
)


# ==================================================
# 13. RISK CATEGORY SUMMARY
# ==================================================

total_valid_cells = int(valid.sum())

total_valid_area = float(
    df.loc[
        valid,
        "Grid_Area_Within_Delhi_km2"
    ].sum()
)

summary_rows = []

for category in RISK_LABELS:

    subset = df[
        df["Environmental_Risk_Category"]
        == category
    ]

    area = float(
        subset["Grid_Area_Within_Delhi_km2"].sum()
    )

    summary_rows.append({
        "Risk_Category": category,

        "Grid_Cells": len(subset),

        "Grid_Percentage":
            len(subset) / total_valid_cells * 100,

        "Area_km2": area,

        "Area_Percentage":
            area / total_valid_area * 100,

        "Mean_Stress_Index":
            subset["Environmental_Stress_Index"].mean(),

        "Mean_LST_2025":
            subset["LST_2025"].mean(),

        "Mean_Recent_Loss_pct":
            subset["Loss_Percentage_2024_2025"].mean(),

        "Historical_Hotspot_Cells":
            int(subset["Historical_Hotspot"].sum()),

        "Mean_Category_Stability_pct":
            subset["Risk_Category_Stability_pct"].mean()
    })

risk_summary = pd.DataFrame(summary_rows)

risk_summary.to_csv(
    DATA / "environmental_risk_summary.csv",
    index=False
)

if risk_summary["Grid_Cells"].sum() != total_valid_cells:
    raise ValueError("Risk category count mismatch.")

print("\nENVIRONMENTAL RISK SUMMARY:")

print(
    risk_summary.round(3)
    .to_string(index=False)
)


# ==================================================
# 14. HIGH-PRIORITY GRIDS
# ==================================================

priority = df[
    df["Environmental_Stress_Index"] >= 60
].copy()

priority = priority.sort_values(
    "Environmental_Stress_Index",
    ascending=False
)

priority["Priority_Stability"] = np.where(
    priority["High_Priority_Stability_pct"] >= 80,
    "Weight-robust",
    "Weight-sensitive"
)

priority.to_csv(
    DATA / "environmental_priority_grids.csv",
    index=False
)

priority_area = float(
    priority["Grid_Area_Within_Delhi_km2"].sum()
)

robust_priority = int(
    (
        priority["Priority_Stability"]
        == "Weight-robust"
    ).sum()
)

print(
    "\nHigh and very high priority cells:",
    len(priority)
)

print(
    "High-priority grid area:",
    round(priority_area, 3),
    "km2"
)

print(
    "Weight-robust priority cells:",
    robust_priority
)


# ==================================================
# 15. EXPORT MASTER DATASETS
# ==================================================

df.to_csv(
    DATA / "delhi_environmental_risk_2025.csv",
    index=False
)

sensitivity_columns = [
    "Latitude",
    "Longitude",
    "Environmental_Stress_Index",
    "Environmental_Risk_Category",
    "Sensitivity_Score_P05",
    "Sensitivity_Score_P95",
    "Risk_Category_Stability_pct",
    "High_Priority_Stability_pct"
]

df[sensitivity_columns].to_csv(
    DATA / "environmental_risk_sensitivity.csv",
    index=False
)


# ==================================================
# 16. RISK DISTRIBUTION CHART
# ==================================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    risk_summary["Risk_Category"],
    risk_summary["Grid_Cells"],
    color=[
        RISK_COLORS[label]
        for label in RISK_LABELS
    ]
)

plt.bar_label(bars, padding=4)

plt.xlabel("Environmental Stress Category")
plt.ylabel("Number of Grid Cells")
plt.title("GeoMind AI - Delhi Environmental Stress")
plt.grid(axis="y", alpha=0.20)
plt.tight_layout()

plt.savefig(
    REPORTS / "environmental_risk_distribution.png",
    dpi=300
)

plt.close()


# ==================================================
# 17. STRESS INDEX HISTOGRAM
# ==================================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["Environmental_Stress_Index"].dropna(),
    bins=25,
    color="#475569",
    edgecolor="white"
)

for threshold in [20, 40, 60, 80]:

    plt.axvline(
        threshold,
        color="red",
        linestyle="--",
        alpha=0.55
    )

plt.xlabel("Environmental Stress Index")
plt.ylabel("Grid Cells")
plt.title("Distribution of Environmental Stress")
plt.xlim(0, 100)
plt.tight_layout()

plt.savefig(
    REPORTS / "environmental_stress_histogram.png",
    dpi=300
)

plt.close()


# ==================================================
# 18. INDICATOR CONTRIBUTION CHART
# ==================================================

contributions = (
    df.loc[valid, contribution_columns]
    .mean()
    .sort_values()
)

contributions.index = (
    contributions.index
    .str.replace(
        "_Contribution", "", regex=False
    )
    .str.replace("_", " ")
)

plt.figure(figsize=(10, 6))

plt.barh(
    contributions.index,
    contributions.values,
    color="#0f766e"
)

plt.xlabel("Mean Weighted Contribution")
plt.title("Environmental Stress Indicator Contributions")
plt.tight_layout()

plt.savefig(
    REPORTS / "environmental_indicator_contributions.png",
    dpi=300
)

plt.close()


# ==================================================
# 19. SENSITIVITY CHART
# ==================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    df.loc[valid, "Environmental_Stress_Index"],
    df.loc[valid, "Risk_Category_Stability_pct"],
    alpha=0.45,
    s=15
)

plt.xlabel("Environmental Stress Index")
plt.ylabel("Category Stability (%)")
plt.title("Sensitivity to Alternative Indicator Weights")
plt.grid(alpha=0.20)
plt.tight_layout()

plt.savefig(
    REPORTS / "environmental_risk_sensitivity.png",
    dpi=300
)

plt.close()


# ==================================================
# 20. INTERACTIVE MAP
# ==================================================

Map = folium.Map(
    location=[28.65, 77.10],
    zoom_start=10,
    tiles="OpenStreetMap",
    prefer_canvas=True
)

risk_layer = folium.FeatureGroup(
    name="Environmental Stress Categories",
    show=True
)

priority_layer = folium.FeatureGroup(
    name="High-Priority Grid Cells",
    show=False
)

hotspot_layer = folium.FeatureGroup(
    name="Historical Vegetation-Loss Hotspots",
    show=False
)

ml_layer = folium.FeatureGroup(
    name="ML Historical Fitted Scores",
    show=False
)

held_out_layer = folium.FeatureGroup(
    name="ML Independent Test Scores",
    show=False
)

stability_layer = folium.FeatureGroup(
    name="Risk Category Stability",
    show=False
)

missing_layer = folium.FeatureGroup(
    name="Insufficient Data",
    show=False
)

ml_colors = LinearColormap(
    ["#2166ac", "#ffffbf", "#d73027"],
    vmin=0,
    vmax=100
)

stability_colors = LinearColormap(
    ["#dc2626", "#eab308", "#15803d"],
    vmin=0,
    vmax=100
)

indicator_colors = LinearColormap(
    ["#15803d", "#eab308", "#dc2626"],
    vmin=0,
    vmax=100
)


def add_marker(
    layer,
    location,
    color,
    tooltip,
    popup=None,
    radius=5
):

    folium.CircleMarker(
        location=location,
        radius=radius,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.85,
        weight=1,
        tooltip=tooltip,
        popup=popup
    ).add_to(layer)


for _, row in df.iterrows():

    location = [
        row["Latitude"],
        row["Longitude"]
    ]

    if not all(np.isfinite(location)):
        continue

    score = row["Environmental_Stress_Index"]

    category = row["Environmental_Risk_Category"]

    if pd.isna(score):

        add_marker(
            missing_layer,
            location,
            "#9ca3af",
            "Insufficient environmental data"
        )

    else:

        popup = folium.Popup(
            f"""
            <b>GeoMind AI</b><hr>
            Stress Index: {score:.2f}/100<br>
            Category: {category}<br>
            Historical vegetation loss:
            {row['Vegetation_Loss_Percentage']:.2f}%<br>
            Recent vegetation loss:
            {row['Loss_Percentage_2024_2025']:.2f}%<br>
            May 2025 LST:
            {row['LST_2025']:.2f} C<br>
            LST change:
            {row['LST_Change_C']:+.2f} C<br>
            NDBI change:
            {row['NDBI_Change']:+.4f}<br>
            Dominant indicator:
            {row['Dominant_Stress_Indicator']}<br>
            Category stability:
            {row['Risk_Category_Stability_pct']:.1f}%<br>
            Latitude: {row['Latitude']:.4f}<br>
            Longitude: {row['Longitude']:.4f}
            """,
            max_width=350
        )

        add_marker(
            risk_layer,
            location,
            RISK_COLORS[category],
            f"{category}: {score:.2f}",
            popup
        )

        if score >= 60:

            add_marker(
                priority_layer,
                location,
                RISK_COLORS[category],
                f"Priority score: {score:.2f}",
                radius=7
            )

        stability = row[
            "Risk_Category_Stability_pct"
        ]

        add_marker(
            stability_layer,
            location,
            stability_colors(stability),
            f"Category stability: {stability:.1f}%"
        )

    if row["Historical_Hotspot"]:

        add_marker(
            hotspot_layer,
            location,
            "#7c3aed",
            "Historical vegetation-loss hotspot",
            radius=6
        )

    ml_score = row["ML_Susceptibility_Score"]

    if pd.notna(ml_score):

        add_marker(
            ml_layer,
            location,
            ml_colors(ml_score),
            f"Historical fitted score: {ml_score:.1f}/100"
        )

    test_score = row["ML_Held_Out_Score"]

    if pd.notna(test_score):

        add_marker(
            held_out_layer,
            location,
            ml_colors(test_score),
            f"Independent test score: {test_score:.1f}/100"
        )


for layer in [
    risk_layer,
    priority_layer,
    hotspot_layer,
    ml_layer,
    held_out_layer,
    stability_layer,
    missing_layer
]:

    layer.add_to(Map)


# ==================================================
# 21. INDIVIDUAL INDICATOR LAYERS
# ==================================================

for indicator in WEIGHTS:

    column = f"{indicator}_Score"

    layer = folium.FeatureGroup(
        name=indicator.replace("_", " "),
        show=False
    )

    for _, row in df.loc[valid].iterrows():

        score = row[column]

        add_marker(
            layer,
            [
                row["Latitude"],
                row["Longitude"]
            ],
            indicator_colors(score),
            (
                f"{indicator.replace('_', ' ')}: "
                f"{score:.1f}/100"
            )
        )

    layer.add_to(Map)


# ==================================================
# 22. MAP LEGEND
# ==================================================

legend_items = ""

for category in RISK_LABELS:

    legend_items += f"""
    <div style="margin:5px 0;">
        <span style="
            display:inline-block;
            width:13px;
            height:13px;
            background:{RISK_COLORS[category]};
            margin-right:6px;
        "></span>
        {category}
    </div>
    """

legend = f"""
<div style="
position:fixed;
bottom:30px;
left:25px;
width:280px;
background:white;
color:black;
padding:15px;
border:1px solid gray;
border-radius:8px;
z-index:9999;
font-size:12px;
max-height:75vh;
overflow:auto;
">
<b style="font-size:18px;">GeoMind AI</b><br>
Delhi Environmental Assessment - 2025
<hr>
<b>Environmental Stress Categories</b>
{legend_items}
<hr>
Valid grid cells: {total_valid_cells}<br>
Priority cells: {len(priority)}<br>
Mean stress:
{df['Environmental_Stress_Index'].mean():.2f}/100
<hr>
<b>Other map layers</b><br>
ML scores: blue (low) to red (high).<br>
Stability: red (low) to green (high).<br>
Indicators: green (low) to red (high).
<hr>
Relative environmental screening index.<br>
ML scores are historical and uncalibrated.<br>
Not a future forecast or health-risk assessment.
</div>
"""

Map.get_root().html.add_child(
    folium.Element(legend)
)

Fullscreen().add_to(Map)

folium.LayerControl(
    collapsed=True
).add_to(Map)

Map.save(
    str(
        REPORTS / "delhi_environmental_risk.html"
    )
)


# ==================================================
# 23. STRUCTURED PROJECT METADATA
# ==================================================

metadata = {
    "project": "GeoMind AI",

    "study_area": "Delhi, India",

    "assessment_year": 2025,

    "observation_period": "May 2020-2025",

    "grid_resolution_m": 1000,

    "total_grid_cells": int(len(df)),

    "valid_risk_cells": total_valid_cells,

    "excluded_risk_cells": int((~valid).sum()),

    "assessed_grid_area_km2": total_valid_area,

    "mean_environmental_stress": float(
        df["Environmental_Stress_Index"].mean()
    ),

    "high_priority_cells": int(len(priority)),

    "high_priority_grid_area_km2": priority_area,

    "weight_robust_priority_cells": robust_priority,

    "indicator_weights": WEIGHTS,

    "indicator_normalization":
        normalization_records,

    "risk_category_thresholds": [
        20, 40, 60, 80
    ],

    "sensitivity_scenarios": SENSITIVITY_RUNS,

    "mean_category_stability_pct": float(
        df["Risk_Category_Stability_pct"].mean()
    ),

    "regression_model":
        model_summary["regression"],

    "classification_model":
        model_summary["classification"],

    "methodological_limitations": [
        "Relative environmental stress screening index",
        "Provisional analyst-assigned weights",
        "Historical and recent vegetation loss overlap",
        "Positive-change normalization is data dependent",
        "Sparse positive changes use observed maximum",
        "Small positive changes may reflect observation variability",
        "NDBI is a built-up index proxy",
        "NDVI decline does not prove deforestation",
        "LST is surface temperature, not air temperature",
        "Endpoint temperature change is not a climate trend",
        "No population or infrastructure exposure model",
        "ML scores are not calibrated probabilities",
        "Future-year forecasting is not validated",
        "Sensitivity ranges are not confidence intervals",
        "Sensitivity analysis varies weights only",
        "Map markers represent grid centroids",
        "Area totals represent classified grid footprints"
    ]
}

with open(
    DATA / "environmental_risk_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        allow_nan=False
    )


# ==================================================
# 24. FINAL OUTPUT
# ==================================================

print("\n" + "=" * 65)
print("GEOMIND AI - ENVIRONMENTAL RISK RESULTS")
print("=" * 65)

print("Total grid cells:", len(df))
print("Valid assessment cells:", total_valid_cells)

print(
    "Assessed grid area:",
    round(total_valid_area, 3),
    "km2"
)

print(
    "Mean Environmental Stress Index:",
    round(
        df["Environmental_Stress_Index"].mean(),
        3
    )
)

print("\nRISK CATEGORY DISTRIBUTION:")

print(
    df["Environmental_Risk_Category"]
    .value_counts()
)

print("\nMEAN INDICATOR CONTRIBUTIONS:")

print(
    contributions.round(4)
    .to_string()
)

print("\nTOP 10 PRIORITY LOCATIONS:")

if priority.empty:

    print(
        "No cells exceed the predefined "
        "high-priority threshold."
    )

else:

    print(
        priority[[
            "Latitude",
            "Longitude",
            "Environmental_Stress_Index",
            "Environmental_Risk_Category",
            "Dominant_Stress_Indicator",
            "High_Priority_Stability_pct"
        ]]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

print("\nFILES GENERATED:")

for filename in [
    "delhi_environmental_risk_2025.csv",
    "environmental_risk_summary.csv",
    "environmental_priority_grids.csv",
    "environmental_risk_sensitivity.csv",
    "risk_indicator_normalization.csv",
    "environmental_risk_metadata.json"
]:

    print(DATA / filename)

for filename in [
    "environmental_risk_distribution.png",
    "environmental_stress_histogram.png",
    "environmental_indicator_contributions.png",
    "environmental_risk_sensitivity.png",
    "delhi_environmental_risk.html"
]:

    print(REPORTS / filename)

print("\nENVIRONMENTAL RISK MAPPING COMPLETED!")
