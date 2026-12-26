
import json
import hashlib
import requests
import numpy as np
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "knowledge_base"

KB.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"

DOCUMENTS_PATH = KB / "documents.json"
EMBEDDINGS_PATH = KB / "embeddings.npy"
MANIFEST_PATH = KB / "manifest.json"


def build_knowledge_base():

    documents = []
    source_hashes = {}

    def add_document(title, content, source):

        documents.append({
            "id": f"D{len(documents) + 1:04d}",
            "title": title,
            "content": str(content),
            "source": source
        })

    def read_csv(filename):

        path = DATA / filename

        if not path.exists():
            raise FileNotFoundError(path)

        source_hashes[filename] = hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()

        return pd.read_csv(path)

    def read_json(filename):

        path = DATA / filename

        if not path.exists():
            raise FileNotFoundError(path)

        source_hashes[filename] = hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    print("=" * 60)
    print("GEOMIND AI - KNOWLEDGE BASE")
    print("=" * 60)

    # ------------------------------------------
    # 1. PROJECT DATA
    # ------------------------------------------

    risk = read_csv(
        "delhi_environmental_risk_2025.csv"
    )

    risk_summary = read_csv(
        "environmental_risk_summary.csv"
    )

    metadata = read_json(
        "environmental_risk_metadata.json"
    )

    models = read_json(
        "ml_model_summary.json"
    )

    regression = read_csv(
        "ml_model_comparison.csv"
    )

    classification = read_csv(
        "ml_classification_comparison.csv"
    )

    importance = read_csv(
        "ml_classification_feature_importance.csv"
    )

    read_csv("ml_feature_importance.csv")

    normalization = read_csv(
        "risk_indicator_normalization.csv"
    )

    priority = read_csv(
        "environmental_priority_grids.csv"
    )

    # ------------------------------------------
    # 2. PROJECT OVERVIEW
    # ------------------------------------------

    add_document(
        "GeoMind AI project overview",
        (
            "GeoMind AI is a geospatial environmental "
            "analysis system for Delhi, India. "
            "It integrates satellite observations, "
            "vegetation change detection, land surface "
            "temperature, built-up index analysis, "
            "spatial hotspot clustering, machine learning "
            "and environmental stress screening. "
            "The study uses May observations from "
            "2020 through 2025 and approximately "
            "1 km spatial grid cells."
        ),
        "GeoMind AI implemented methodology"
    )

    # ------------------------------------------
    # 3. METHODOLOGY DOCUMENTS
    # ------------------------------------------

    methodology = [
        (
            "NDVI interpretation",
            "NDVI is calculated as (NIR - Red) / "
            "(NIR + Red). Higher positive values "
            "generally indicate greener vegetation. "
            "Negative values may occur over water "
            "and other non-vegetated surfaces. "
            "NDVI is a spectral vegetation indicator, "
            "not a direct measurement of biodiversity "
            "or tree cover."
        ),
        (
            "Sentinel-2 vegetation methodology",
            "GeoMind AI uses Sentinel-2 surface "
            "reflectance harmonized imagery. "
            "May observations are filtered for scene "
            "cloud cover below 30 percent and masked "
            "using the scene classification layer. "
            "Annual NDVI composites use median "
            "per-image NDVI values."
        ),
        (
            "Vegetation change detection",
            "Pixel-level NDVI decline of at least "
            "0.10 is classified as detected vegetation "
            "loss. An increase of at least 0.10 is "
            "classified as vegetation gain. "
            "Smaller absolute changes are classified "
            "as stable. NDVI decline does not by itself "
            "establish deforestation or its cause."
        ),
        (
            "NDBI methodology",
            "The Normalized Difference Built-up Index "
            "is calculated as (SWIR - NIR) / "
            "(SWIR + NIR). Sentinel-2 bands B11 "
            "and B8 are used. NDBI is a spectral "
            "proxy and can respond to bare soil, "
            "moisture and other surface conditions. "
            "An increase does not prove construction."
        ),
        (
            "Land surface temperature",
            "Land surface temperature is derived "
            "from Landsat 8 and 9 Collection 2 "
            "Level 2 surface temperature observations. "
            "The ST_B10 band is converted to Celsius "
            "using DN * 0.00341802 + 149 - 273.15. "
            "Annual May median composites are used. "
            "LST measures surface temperature, "
            "not ambient air temperature."
        ),
        (
            "Spatial hotspot detection",
            "Historical vegetation-loss hotspots "
            "are identified using DBSCAN on candidate "
            "1 km grid cells. Candidates contain "
            "at least 0.15 square kilometres of "
            "detected NDVI loss between 2020 and 2025. "
            "The clustering distance is 1600 metres "
            "and minimum samples is 3. "
            "Cluster membership is descriptive, "
            "not proof of a statistically significant "
            "environmental hazard."
        ),
        (
            "Machine learning regression",
            "Regression estimates grid-level NDVI "
            "change between 2024 and 2025. "
            "Predictors contain annual NDVI, NDBI "
            "and LST values from 2020 through 2024 "
            "and historical summary statistics. "
            "Ridge Regression, Random Forest and "
            "Gradient Boosting were compared using "
            "spatial cross-validation."
        ),
        (
            "Machine learning classification",
            "The positive classification target "
            "represents grid cells where at least "
            "5 percent of valid observed area "
            "experienced pixel-level NDVI decline "
            "of at least 0.10 between 2024 and 2025. "
            "The threshold is operational and "
            "not an established ecological standard. "
            "Class weighting addresses remaining "
            "class imbalance."
        ),
        (
            "Spatial machine learning validation",
            "Machine learning uses spatial blocks "
            "to separate training and test observations. "
            "Model selection is based on training "
            "cross-validation rather than test scores. "
            "Spatial holdout evaluates historical "
            "spatial generalization, not future-year "
            "forecasting."
        ),
        (
            "Environmental stress interpretation",
            "The Environmental Stress Index is a "
            "relative composite screening score "
            "from 0 to 100. It combines historical "
            "vegetation loss, recent vegetation loss, "
            "current thermal stress, positive "
            "temperature change and positive NDBI "
            "change. The weights and thresholds "
            "are analyst-defined. The index does "
            "not measure absolute environmental "
            "hazard or human health risk."
        ),
        (
            "Environmental risk categories",
            "Environmental Stress Index categories "
            "are Very Low below 20, Low from 20 "
            "to below 40, Moderate from 40 to "
            "below 60, High from 60 to below 80, "
            "and Very High from 80 to 100. "
            "High-priority cells have scores "
            "of at least 60."
        ),
        (
            "Weight sensitivity analysis",
            "Sensitivity analysis evaluates 1000 "
            "alternative weight scenarios. "
            "Each original indicator weight is "
            "perturbed by up to 30 percent and "
            "renormalized. Category stability is "
            "the percentage of scenarios retaining "
            "the original category. It is not a "
            "statistical confidence interval or "
            "measure of scientific accuracy."
        ),
        (
            "ML susceptibility interpretation",
            "Random Forest classification scores "
            "are uncalibrated historical model scores. "
            "Full-area fitted scores include training "
            "observations. Independent held-out scores "
            "are available separately. Neither layer "
            "constitutes a validated future forecast. "
            "ML scores are excluded from the "
            "observed environmental stress index."
        ),
        (
            "Environmental intervention guidance",
            "Potential interventions include field "
            "verification, vegetation protection, "
            "urban greening, investigation of land "
            "cover changes and heat mitigation. "
            "Recommendations must be presented "
            "as conditional options rather than "
            "confirmed site-specific prescriptions. "
            "Population exposure, land ownership, "
            "local planning constraints and field "
            "conditions require additional evidence."
        )
    ]

    for title, content in methodology:

        add_document(
            title,
            content,
            "GeoMind AI implemented methodology"
        )

    # ------------------------------------------
    # 4. ACTUAL PROJECT RESULTS
    # ------------------------------------------

    for key, value in metadata.items():

        add_document(
            f"Environmental assessment: {key}",
            json.dumps(
                {key: value},
                ensure_ascii=False
            ),
            "environmental_risk_metadata.json"
        )

    for key, value in models.items():

        add_document(
            f"Machine learning results: {key}",
            json.dumps(
                {key: value},
                ensure_ascii=False
            ),
            "ml_model_summary.json"
        )

    tables = [
        (
            risk_summary,
            "Environmental risk category",
            "environmental_risk_summary.csv"
        ),
        (
            regression,
            "Regression model performance",
            "ml_model_comparison.csv"
        ),
        (
            classification,
            "Classification model performance",
            "ml_classification_comparison.csv"
        ),
        (
            importance.head(15),
            "Classification feature importance",
            "ml_classification_feature_importance.csv"
        ),
        (
            normalization,
            "Environmental indicator normalization",
            "risk_indicator_normalization.csv"
        )
    ]

    for table, title, source in tables:

        for _, row in table.iterrows():

            add_document(
                title,
                row.to_json(),
                source
            )

    # ------------------------------------------
    # 5. ANNUAL ENVIRONMENTAL STATISTICS
    # ------------------------------------------

    for year in range(2020, 2026):

        record = {"Year": year}

        for variable in ["NDVI", "NDBI", "LST"]:

            column = f"{variable}_{year}"

            values = risk[column].dropna()

            record[f"{variable}_Mean"] = float(
                values.mean()
            )

            record[f"{variable}_Min"] = float(
                values.min()
            )

            record[f"{variable}_Max"] = float(
                values.max()
            )

            record[f"{variable}_Valid_Cells"] = int(
                len(values)
            )

        add_document(
            f"Annual environmental statistics {year}",
            (
                "Unweighted grid-cell statistics. "
                + json.dumps(record)
            ),
            "delhi_environmental_risk_2025.csv"
        )

    # ------------------------------------------
    # 6. PRIORITY LOCATION DOCUMENTS
    # ------------------------------------------

    priority_columns = [
        "Latitude",
        "Longitude",
        "Environmental_Stress_Index",
        "Environmental_Risk_Category",
        "Dominant_Stress_Indicator",
        "High_Priority_Stability_pct",
        "Vegetation_Loss_Percentage",
        "Loss_Percentage_2024_2025",
        "LST_2025",
        "LST_Change_C",
        "NDBI_Change"
    ]

    for _, row in priority[
        priority_columns
    ].iterrows():

        add_document(
            "High-priority environmental grid",
            row.to_json(),
            "environmental_priority_grids.csv"
        )

    print("Knowledge documents:", len(documents))

    # ------------------------------------------
    # 7. GENERATE EMBEDDINGS
    # ------------------------------------------

    vectors = []
    batch_size = 16

    for start in range(
        0, len(documents), batch_size
    ):

        batch = documents[
            start:start + batch_size
        ]

        texts = [
            "search_document: "
            + doc["title"]
            + "\n"
            + doc["content"]
            for doc in batch
        ]

        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={
                "model": EMBED_MODEL,
                "input": texts,
                "keep_alive": "2m"
            },
            timeout=300
        )

        response.raise_for_status()

        embeddings = response.json()[
            "embeddings"
        ]

        if len(embeddings) != len(batch):
            raise ValueError(
                "Embedding batch size mismatch."
            )

        vectors.extend(embeddings)

        print(
            "Embedded:",
            min(
                start + batch_size,
                len(documents)
            ),
            "/",
            len(documents)
        )

    matrix = np.asarray(
        vectors,
        dtype=np.float32
    )

    if not np.isfinite(matrix).all():
        raise ValueError("Invalid embeddings.")

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    if (norms == 0).any():
        raise ValueError("Zero-length embedding.")

    matrix = matrix / norms

    # ------------------------------------------
    # 8. SAVE KNOWLEDGE BASE
    # ------------------------------------------

    DOCUMENTS_PATH.write_text(
        json.dumps(
            documents,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    np.save(
        EMBEDDINGS_PATH,
        matrix
    )

    manifest = {
        "embedding_model": EMBED_MODEL,
        "document_count": len(documents),
        "embedding_dimensions": matrix.shape[1],
        "hash_format": "normalized-lf-v1",
        "source_hashes": source_hashes
    }

    MANIFEST_PATH.write_text(
        json.dumps(
            manifest,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nEmbedding matrix:", matrix.shape)

    print("\nFILES GENERATED:")
    print(DOCUMENTS_PATH)
    print(EMBEDDINGS_PATH)
    print(MANIFEST_PATH)

    print("\nKNOWLEDGE BASE COMPLETED!")


if __name__ == "__main__":

    build_knowledge_base()
