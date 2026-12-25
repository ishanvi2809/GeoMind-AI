
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import folium
import json

from pathlib import Path

from sklearn.base import clone

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.linear_model import (
    Ridge,
    LogisticRegression
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    StratifiedGroupKFold,
    cross_validate
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve
)

from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight

from branca.colormap import LinearColormap
from folium.plugins import Fullscreen


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

REPORTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

REG_TARGET = "NDVI_Change_2024_2025"
CLS_TARGET = "Target_Loss_5pct"

LOSS_THRESHOLD = 5
PROBABILITY_THRESHOLD = 0.50

N_FOLDS = 5


# ==================================================
# 2. LOAD AND VALIDATE DATA
# ==================================================

df = pd.read_csv(
    DATA / "delhi_ml_features_2020_2025.csv"
)

predictors = pd.read_csv(
    DATA / "ml_predictor_columns.csv"
)["Feature"].tolist()

df = df.replace([np.inf, -np.inf], np.nan)

allowed_predictors = {
    f"{variable}_{year}"
    for variable in ["NDVI", "NDBI", "LST"]
    for year in range(2020, 2025)
}

allowed_predictors.update({
    f"{variable}_Historical_{stat}"
    for variable in ["NDVI", "NDBI", "LST"]
    for stat in ["Mean", "StdDev", "Trend"]
})

if (
    len(predictors) != 24
    or set(predictors) != allowed_predictors
):
    raise ValueError(
        "Unexpected predictors or possible data leakage!"
    )

required = predictors + [
    REG_TARGET,
    CLS_TARGET,
    "Latitude",
    "Longitude",
    "Spatial_Block",
    "Loss_Percentage_2024_2025"
]

missing = [
    column for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(
    subset=predictors + [
        "Latitude",
        "Longitude",
        "Spatial_Block"
    ]
).reset_index(drop=True)

X = df[predictors]
groups = df["Spatial_Block"]

print("=" * 65)
print("GEOMIND AI - MACHINE LEARNING")
print("=" * 65)

print("Predictor-ready cells:", len(df))
print("Historical predictors:", len(predictors))
print("Spatial blocks:", groups.nunique())

print("\nClassification target distribution:")
print(df[CLS_TARGET].value_counts(dropna=False))


# ==================================================
# 3. SHARED SPATIAL TRAIN-TEST SPLIT
# ==================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, groups=groups)
)

train_blocks = set(groups.iloc[train_idx])
test_blocks = set(groups.iloc[test_idx])

assert not train_blocks.intersection(test_blocks)

df["Dataset_Split"] = "Training"
df.loc[test_idx, "Dataset_Split"] = "Test"

print("\nTraining cells:", len(train_idx))
print("Testing cells:", len(test_idx))
print("Training blocks:", len(train_blocks))
print("Testing blocks:", len(test_blocks))
print("Spatial overlap: 0")


# ==================================================
# 4. REGRESSION DATA
# ==================================================

reg_train = df.iloc[train_idx].dropna(
    subset=[REG_TARGET]
)

reg_test = df.iloc[test_idx].dropna(
    subset=[REG_TARGET]
)

X_reg_train = reg_train[predictors]
X_reg_test = reg_test[predictors]

y_reg_train = reg_train[REG_TARGET]
y_reg_test = reg_test[REG_TARGET]

reg_groups = reg_train["Spatial_Block"]

reg_cv = GroupKFold(n_splits=N_FOLDS)

reg_models = {
    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    )
}


# ==================================================
# 5. REGRESSION MODEL TRAINING
# ==================================================

reg_results = []

baseline = np.zeros(len(y_reg_test))

baseline_mae = mean_absolute_error(
    y_reg_test, baseline
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_reg_test, baseline)
)

print("\nREGRESSION BASELINE")
print("Persistence MAE:", baseline_mae)
print("Persistence RMSE:", baseline_rmse)

for name, model in reg_models.items():

    print("\nTraining regression:", name)

    scores = cross_validate(
        model,
        X_reg_train,
        y_reg_train,
        groups=reg_groups,
        cv=reg_cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1,
        error_score="raise"
    )

    model.fit(X_reg_train, y_reg_train)

    pred = model.predict(X_reg_test)

    reg_results.append({
        "Model": name,
        "CV_MAE": -scores["test_MAE"].mean(),
        "CV_RMSE": -scores["test_RMSE"].mean(),
        "CV_R2": scores["test_R2"].mean(),
        "Test_MAE": mean_absolute_error(
            y_reg_test, pred
        ),
        "Test_RMSE": np.sqrt(
            mean_squared_error(y_reg_test, pred)
        ),
        "Test_R2": r2_score(y_reg_test, pred)
    })

reg_comparison = (
    pd.DataFrame(reg_results)
    .sort_values("CV_RMSE")
    .reset_index(drop=True)
)

best_reg_name = reg_comparison.iloc[0]["Model"]
best_reg = reg_models[best_reg_name]

reg_comparison.to_csv(
    DATA / "ml_model_comparison.csv",
    index=False
)

reg_pred = best_reg.predict(X_reg_test)

print("\nREGRESSION MODEL COMPARISON:")
print(reg_comparison.round(4).to_string(index=False))

print("\nSelected regression model:", best_reg_name)


# ==================================================
# 6. CLASSIFICATION DATA
# ==================================================

cls_train = df.iloc[train_idx].dropna(
    subset=[CLS_TARGET]
)

cls_test = df.iloc[test_idx].dropna(
    subset=[CLS_TARGET]
)

X_cls_train = cls_train[predictors]
X_cls_test = cls_test[predictors]

y_cls_train = cls_train[CLS_TARGET].astype(int)
y_cls_test = cls_test[CLS_TARGET].astype(int)

cls_groups = cls_train["Spatial_Block"]

if (
    y_cls_train.nunique() != 2
    or y_cls_test.nunique() != 2
):
    raise ValueError(
        "Both classes must occur in train and test sets."
    )

print("\nCLASSIFICATION TRAINING DISTRIBUTION:")
print(y_cls_train.value_counts())

print("\nCLASSIFICATION TEST DISTRIBUTION:")
print(y_cls_test.value_counts())

negative_count = (y_cls_train == 0).sum()
positive_count = (y_cls_train == 1).sum()

print(
    "\nTraining imbalance ratio:",
    round(negative_count / positive_count, 3)
)

print(
    "No-skill average precision:",
    round(y_cls_test.mean(), 4)
)

print(
    "Majority-class accuracy:",
    round(
        max(y_cls_test.mean(), 1 - y_cls_test.mean()),
        4
    )
)


# ==================================================
# 7. CLASSIFICATION MODELS
# ==================================================

cls_models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    )
}

cls_cv = StratifiedGroupKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)


def fit_classifier(name, model, X_data, y_data):

    if name == "Gradient Boosting":

        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_data
        )

        model.fit(
            X_data,
            y_data,
            sample_weight=weights
        )

    else:
        model.fit(X_data, y_data)

    return model


def classification_metrics(y_true, scores):

    predictions = (
        scores >= PROBABILITY_THRESHOLD
    ).astype(int)

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),

        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true, scores
        ),

        "Average_Precision": average_precision_score(
            y_true, scores
        )
    }


# ==================================================
# 8. SPATIAL CLASSIFICATION VALIDATION
# ==================================================

folds = list(
    cls_cv.split(
        X_cls_train,
        y_cls_train,
        cls_groups
    )
)

for fold_number, (tr, va) in enumerate(folds, 1):

    if (
        y_cls_train.iloc[tr].nunique() != 2
        or y_cls_train.iloc[va].nunique() != 2
    ):
        raise ValueError(
            f"Insufficient class support in fold {fold_number}"
        )

    print(
        f"Fold {fold_number}:",
        "validation positives =",
        int(y_cls_train.iloc[va].sum())
    )

cls_results = []

for name, model in cls_models.items():

    print("\nTraining classifier:", name)

    fold_metrics = []

    for tr, va in folds:

        fold_model = clone(model)

        fold_model = fit_classifier(
            name,
            fold_model,
            X_cls_train.iloc[tr],
            y_cls_train.iloc[tr]
        )

        scores = fold_model.predict_proba(
            X_cls_train.iloc[va]
        )[:, 1]

        fold_metrics.append(
            classification_metrics(
                y_cls_train.iloc[va],
                scores
            )
        )

    cv_metrics = pd.DataFrame(
        fold_metrics
    ).mean()

    model = fit_classifier(
        name,
        model,
        X_cls_train,
        y_cls_train
    )

    cls_models[name] = model

    test_scores = model.predict_proba(
        X_cls_test
    )[:, 1]

    test_metrics = classification_metrics(
        y_cls_test,
        test_scores
    )

    result = {"Model": name}

    result.update({
        f"CV_{key}": value
        for key, value in cv_metrics.items()
    })

    result.update({
        f"Test_{key}": value
        for key, value in test_metrics.items()
    })

    cls_results.append(result)


# ==================================================
# 9. SELECT BEST CLASSIFIER
# ==================================================

cls_comparison = (
    pd.DataFrame(cls_results)
    .sort_values(
        "CV_Average_Precision",
        ascending=False
    )
    .reset_index(drop=True)
)

best_cls_name = cls_comparison.iloc[0]["Model"]
best_cls = cls_models[best_cls_name]

cls_comparison.to_csv(
    DATA / "ml_classification_comparison.csv",
    index=False
)

cls_scores = best_cls.predict_proba(
    X_cls_test
)[:, 1]

cls_pred = (
    cls_scores >= PROBABILITY_THRESHOLD
).astype(int)

print("\nCLASSIFICATION MODEL COMPARISON:")

display_columns = [
    "Model",
    "CV_Average_Precision",
    "CV_F1",
    "Test_Average_Precision",
    "Test_Precision",
    "Test_Recall",
    "Test_F1",
    "Test_ROC_AUC",
    "Test_Balanced_Accuracy"
]

print(
    cls_comparison[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nSelected classifier:", best_cls_name)

cm = confusion_matrix(
    y_cls_test,
    cls_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)


# ==================================================
# 10. EXPORT HELD-OUT PREDICTIONS
# ==================================================

reg_test_results = reg_test[[
    "Latitude",
    "Longitude",
    "NDVI_2024",
    "NDVI_2025",
    "Spatial_Block"
]].copy()

reg_test_results["Actual_NDVI_Change"] = (
    y_reg_test.to_numpy()
)

reg_test_results["Predicted_NDVI_Change"] = reg_pred

reg_test_results["Prediction_Error"] = (
    reg_test_results["Actual_NDVI_Change"]
    - reg_pred
)

reg_test_results.to_csv(
    DATA / "ml_test_predictions.csv",
    index=False
)

cls_test_results = cls_test[[
    "Latitude",
    "Longitude",
    "Spatial_Block",
    "Loss_Percentage_2024_2025"
]].copy()

cls_test_results["Actual_Class"] = (
    y_cls_test.to_numpy()
)

cls_test_results["Predicted_Class"] = cls_pred
cls_test_results["Classification_Score"] = cls_scores

cls_test_results.to_csv(
    DATA / "ml_classification_test_predictions.csv",
    index=False
)


# ==================================================
# 11. FEATURE IMPORTANCE
# ==================================================

def export_importance(
    model,
    X_test,
    y_test,
    scoring,
    csv_name,
    chart_name,
    title
):

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=1
    )

    table = pd.DataFrame({
        "Feature": predictors,
        "Importance": importance.importances_mean,
        "Importance_Std": importance.importances_std
    }).sort_values(
        "Importance",
        ascending=False
    )

    table.to_csv(
        DATA / csv_name,
        index=False
    )

    top = table.head(15)

    plt.figure(figsize=(10, 7))

    plt.barh(
        top["Feature"],
        top["Importance"],
        xerr=top["Importance_Std"]
    )

    plt.gca().invert_yaxis()
    plt.xlabel("Permutation Importance")
    plt.title(title)
    plt.tight_layout()

    plt.savefig(
        REPORTS / chart_name,
        dpi=300
    )

    plt.close()

    return table


reg_importance = export_importance(
    best_reg,
    X_reg_test,
    y_reg_test,
    "neg_mean_absolute_error",
    "ml_feature_importance.csv",
    "ml_feature_importance.png",
    "GeoMind AI - Regression Feature Importance"
)

cls_importance = export_importance(
    best_cls,
    X_cls_test,
    y_cls_test,
    "average_precision",
    "ml_classification_feature_importance.csv",
    "ml_classification_feature_importance.png",
    "GeoMind AI - Classification Feature Importance"
)


# ==================================================
# 12. REGRESSION CHARTS
# ==================================================

plt.figure(figsize=(8, 7))

plt.scatter(
    y_reg_test,
    reg_pred,
    alpha=0.55
)

lower = min(y_reg_test.min(), reg_pred.min())
upper = max(y_reg_test.max(), reg_pred.max())

plt.plot(
    [lower, upper],
    [lower, upper],
    "r--"
)

plt.xlabel("Actual NDVI Change")
plt.ylabel("Predicted NDVI Change")
plt.title(f"Spatial Test Predictions - {best_reg_name}")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_actual_vs_predicted.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(9, 5))

plt.bar(
    reg_comparison["Model"],
    reg_comparison["CV_RMSE"]
)

plt.ylabel("Cross-Validation RMSE")
plt.title("GeoMind AI - Regression Comparison")
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_model_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 13. CLASSIFICATION CHARTS
# ==================================================

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Below 5% loss",
        "At least 5% loss"
    ]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

plt.title(f"Confusion Matrix - {best_cls_name}")
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_confusion_matrix.png",
    dpi=300
)

plt.close()

# Precision-recall curve

plt.figure(figsize=(8, 6))

for name, model in cls_models.items():

    scores = model.predict_proba(
        X_cls_test
    )[:, 1]

    precision, recall, _ = precision_recall_curve(
        y_cls_test,
        scores
    )

    ap = average_precision_score(
        y_cls_test,
        scores
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})"
    )

plt.axhline(
    y_cls_test.mean(),
    linestyle="--",
    color="gray",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Spatial Test Precision-Recall Curves")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_precision_recall.png",
    dpi=300
)

plt.close()

# ROC curves

plt.figure(figsize=(8, 6))

for name, model in cls_models.items():

    scores = model.predict_proba(
        X_cls_test
    )[:, 1]

    fpr, tpr, _ = roc_curve(
        y_cls_test,
        scores
    )

    auc = roc_auc_score(
        y_cls_test,
        scores
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Spatial Test ROC Curves")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_roc_curves.png",
    dpi=300
)

plt.close()

# Classification model comparison

plt.figure(figsize=(9, 5))

plt.bar(
    cls_comparison["Model"],
    cls_comparison["CV_Average_Precision"]
)

plt.ylabel("CV Average Precision")
plt.title("GeoMind AI - Classification Comparison")
plt.tight_layout()

plt.savefig(
    REPORTS / "ml_classification_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 14. PRESERVE INDEPENDENT TEST PREDICTIONS
# ==================================================

df["Held_Out_Prediction"] = np.nan

df.loc[
    reg_test.index,
    "Held_Out_Prediction"
] = reg_pred

df["Held_Out_Classification_Score"] = np.nan

df.loc[
    cls_test.index,
    "Held_Out_Classification_Score"
] = cls_scores

df["Held_Out_Predicted_Class"] = np.nan

df.loc[
    cls_test.index,
    "Held_Out_Predicted_Class"
] = cls_pred


# ==================================================
# 15. REFIT FINAL MODELS
# ==================================================

reg_all = df.dropna(subset=[REG_TARGET])
cls_all = df.dropna(subset=[CLS_TARGET])

final_reg = clone(best_reg)

final_reg.fit(
    reg_all[predictors],
    reg_all[REG_TARGET]
)

final_cls = fit_classifier(
    best_cls_name,
    clone(best_cls),
    cls_all[predictors],
    cls_all[CLS_TARGET].astype(int)
)

joblib.dump(
    {
        "model": final_reg,
        "predictors": predictors,
        "target": REG_TARGET,
        "model_name": best_reg_name,
        "predictor_end_year": 2024,
        "target_year": 2025
    },
    MODELS / "ndvi_prediction_model.joblib"
)

joblib.dump(
    {
        "model": final_cls,
        "predictors": predictors,
        "target": CLS_TARGET,
        "model_name": best_cls_name,
        "loss_threshold_pct": LOSS_THRESHOLD,
        "classification_score_threshold": (
            PROBABILITY_THRESHOLD
        ),
        "predictor_end_year": 2024,
        "target_year": 2025,
        "calibrated": False
    },
    MODELS / "vegetation_loss_classifier.joblib"
)


# ==================================================
# 16. FULL-AREA FITTED ESTIMATES
# ==================================================

df["Fitted_NDVI_Change"] = final_reg.predict(X)

df["Fitted_NDVI_2025"] = (
    df["NDVI_2024"]
    + df["Fitted_NDVI_Change"]
)

df["Fitted_Classification_Score"] = (
    final_cls.predict_proba(X)[:, 1]
)

df["Fitted_Predicted_Class"] = (
    df["Fitted_Classification_Score"]
    >= PROBABILITY_THRESHOLD
).astype(int)

df.to_csv(
    DATA / "ml_spatial_predictions.csv",
    index=False
)


# ==================================================
# 17. REGRESSION MAP
# ==================================================

reg_map = folium.Map(
    location=[28.65, 77.10],
    zoom_start=10,
    tiles="OpenStreetMap",
    prefer_canvas=True
)

reg_colors = LinearColormap(
    [
        "#b2182b",
        "#ef8a62",
        "#f7f7f7",
        "#67a9cf",
        "#2166ac"
    ],
    vmin=-0.10,
    vmax=0.10,
    caption="NDVI Change: 2024-2025"
)

reg_layers = [
    (
        "Actual NDVI Change",
        REG_TARGET,
        False
    ),
    (
        "Model Fitted Estimates",
        "Fitted_NDVI_Change",
        False
    ),
    (
        "Independent Test Predictions",
        "Held_Out_Prediction",
        True
    )
]

for layer_name, column, show in reg_layers:

    layer = folium.FeatureGroup(
        name=layer_name,
        show=show
    )

    for _, row in df.dropna(
        subset=[column]
    ).iterrows():

        value = row[column]

        color = reg_colors(
            np.clip(value, -0.10, 0.10)
        )

        folium.CircleMarker(
            location=[
                row["Latitude"],
                row["Longitude"]
            ],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=1,
            tooltip=f"NDVI change: {value:+.4f}"
        ).add_to(layer)

    layer.add_to(reg_map)

reg_colors.add_to(reg_map)

Fullscreen().add_to(reg_map)

folium.LayerControl(
    collapsed=False
).add_to(reg_map)

reg_map.save(
    str(REPORTS / "delhi_ml_predictions.html")
)


# ==================================================
# 18. CLASSIFICATION MAP
# ==================================================

cls_map = folium.Map(
    location=[28.65, 77.10],
    zoom_start=10,
    tiles="OpenStreetMap",
    prefer_canvas=True
)

score_colors = LinearColormap(
    [
        "#2166ac",
        "#67a9cf",
        "#ffffbf",
        "#fdae61",
        "#d73027"
    ],
    vmin=0,
    vmax=1,
    caption="Uncalibrated Vegetation-Loss Model Score"
)

actual_layer = folium.FeatureGroup(
    name="Observed Loss Classes",
    show=False
)

fitted_layer = folium.FeatureGroup(
    name="Full-Area Fitted Scores",
    show=False
)

test_layer = folium.FeatureGroup(
    name="Independent Test Scores",
    show=True
)

error_layer = folium.FeatureGroup(
    name="Test Classification Errors",
    show=False
)

for _, row in df.iterrows():

    location = [
        row["Latitude"],
        row["Longitude"]
    ]

    actual = row[CLS_TARGET]

    loss = row["Loss_Percentage_2024_2025"]

    fitted_score = row[
        "Fitted_Classification_Score"
    ]

    held_score = row[
        "Held_Out_Classification_Score"
    ]

    if pd.notna(actual):

        color = (
            "#d73027"
            if actual == 1
            else "#2166ac"
        )

        folium.CircleMarker(
            location=location,
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.85,
            tooltip=f"Observed loss: {loss:.2f}%"
        ).add_to(actual_layer)

    folium.CircleMarker(
        location=location,
        radius=5,
        color=score_colors(fitted_score),
        fill=True,
        fill_opacity=0.85,
        tooltip=(
            f"Fitted score: {fitted_score:.3f}"
        )
    ).add_to(fitted_layer)

    if pd.notna(held_score):

        folium.CircleMarker(
            location=location,
            radius=6,
            color=score_colors(held_score),
            fill=True,
            fill_opacity=0.85,
            tooltip=(
                f"Held-out score: {held_score:.3f}"
            ),
            popup=(
                f"Observed loss: {loss:.2f}%<br>"
                f"Model score: {held_score:.3f}<br>"
                f"Actual class: {int(actual)}"
            )
        ).add_to(test_layer)

        predicted = int(
            held_score >= PROBABILITY_THRESHOLD
        )

        if predicted != actual:

            error_type = (
                "False Positive"
                if predicted == 1
                else "False Negative"
            )

            error_color = (
                "#f59e0b"
                if predicted == 1
                else "#9333ea"
            )

            folium.CircleMarker(
                location=location,
                radius=7,
                color=error_color,
                fill=True,
                fill_opacity=0.90,
                tooltip=error_type
            ).add_to(error_layer)

actual_layer.add_to(cls_map)
fitted_layer.add_to(cls_map)
test_layer.add_to(cls_map)
error_layer.add_to(cls_map)

score_colors.add_to(cls_map)

legend = f"""
<div style="
position:fixed;
bottom:35px;
left:30px;
width:280px;
background:white;
padding:15px;
border:1px solid gray;
border-radius:8px;
z-index:9999;
color:black;
font-size:13px;">
<b style="font-size:18px;">GeoMind AI</b>
<hr>
<b>Vegetation-Loss Classification</b><br>
Model: {best_cls_name}<br>
Grid loss threshold: {LOSS_THRESHOLD}%<br>
Pixel NDVI decline: at least 0.10<br>
Test average precision:
{cls_comparison.iloc[0]["Test_Average_Precision"]:.3f}
<hr>
Orange errors: False positives<br>
Purple errors: False negatives
<hr>
Historical spatial prediction.<br>
Scores are not calibrated probabilities.<br>
Not a future forecast.
</div>
"""

cls_map.get_root().html.add_child(
    folium.Element(legend)
)

Fullscreen().add_to(cls_map)

folium.LayerControl(
    collapsed=False
).add_to(cls_map)

cls_map.save(
    str(
        REPORTS
        / "delhi_vegetation_loss_classification.html"
    )
)


# ==================================================
# 19. SAVE MODEL SUMMARY
# ==================================================

summary = {
    "predictor_count": len(predictors),
    "total_cells": len(df),
    "training_cells": len(train_idx),
    "testing_cells": len(test_idx),
    "spatial_blocks": int(groups.nunique()),
    "spatial_overlap": 0,

    "regression": {
        "selected_model": best_reg_name,
        "baseline_rmse": float(baseline_rmse),
        "test_rmse": float(
            reg_comparison.iloc[0]["Test_RMSE"]
        ),
        "test_r2": float(
            reg_comparison.iloc[0]["Test_R2"]
        )
    },

    "classification": {
        "selected_model": best_cls_name,
        "loss_threshold_pct": LOSS_THRESHOLD,
        "score_threshold": PROBABILITY_THRESHOLD,
        "positive_training_cells": int(
            y_cls_train.sum()
        ),
        "positive_testing_cells": int(
            y_cls_test.sum()
        ),
        "no_skill_average_precision": float(
            y_cls_test.mean()
        ),
        "test_average_precision": float(
            cls_comparison.iloc[0][
                "Test_Average_Precision"
            ]
        ),
        "test_precision": float(
            cls_comparison.iloc[0]["Test_Precision"]
        ),
        "test_recall": float(
            cls_comparison.iloc[0]["Test_Recall"]
        ),
        "test_f1": float(
            cls_comparison.iloc[0]["Test_F1"]
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "calibrated": False
    },

    "validation_scope": (
        "Historical spatial holdout, "
        "not future-year validation"
    )
}

with open(
    DATA / "ml_model_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==================================================
# 20. FINAL OUTPUT
# ==================================================

print("\n" + "=" * 65)
print("GEOMIND AI - FINAL MACHINE LEARNING RESULTS")
print("=" * 65)

print("\nBEST REGRESSION MODEL:", best_reg_name)

print(
    reg_comparison.round(4)
    .to_string(index=False)
)

print("\nBEST CLASSIFICATION MODEL:", best_cls_name)

print(
    cls_comparison[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nTOP CLASSIFICATION FEATURES:")

print(
    cls_importance.head(10)
    .round(5)
    .to_string(index=False)
)

print("\nCONFUSION MATRIX:")
print(cm)

print("\nCLASSIFICATION BASELINE AP:",
      round(y_cls_test.mean(), 4))

print(
    "SELECTED CLASSIFIER TEST AP:",
    round(
        cls_comparison.iloc[0][
            "Test_Average_Precision"
        ],
        4
    )
)

print("\nFILES GENERATED:")

for filename in [
    "ml_model_comparison.csv",
    "ml_classification_comparison.csv",
    "ml_test_predictions.csv",
    "ml_classification_test_predictions.csv",
    "ml_feature_importance.csv",
    "ml_classification_feature_importance.csv",
    "ml_spatial_predictions.csv",
    "ml_model_summary.json"
]:
    print(DATA / filename)

for filename in [
    "ml_actual_vs_predicted.png",
    "ml_model_comparison.png",
    "ml_feature_importance.png",
    "ml_classification_feature_importance.png",
    "ml_confusion_matrix.png",
    "ml_precision_recall.png",
    "ml_roc_curves.png",
    "ml_classification_comparison.png",
    "delhi_ml_predictions.html",
    "delhi_vegetation_loss_classification.html"
]:
    print(REPORTS / filename)

print(MODELS / "ndvi_prediction_model.joblib")
print(MODELS / "vegetation_loss_classifier.joblib")

print("\nMACHINE LEARNING COMPLETED!")
