
import json
import re
import hashlib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import requests
import numpy as np
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "knowledge_base"

OLLAMA_URL = "http://127.0.0.1:11434"


class GeoMindRetriever:

    def __init__(self):

        self.documents = json.loads(
            (KB / "documents.json").read_text(
                encoding="utf-8"
            )
        )

        self.embeddings = np.load(
            KB / "embeddings.npy",
            allow_pickle=False
        )

        self.manifest = json.loads(
            (KB / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        self.embedding_model = self.manifest[
            "embedding_model"
        ]

        if (
            len(self.documents)
            != len(self.embeddings)
        ):
            raise ValueError(
                "Knowledge base size mismatch."
            )

        self.verify_sources()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.text_matrix = self.vectorizer.fit_transform([
            (doc["title"] + " ") * 3 + doc["content"] for doc in self.documents
        ])

        self.risk = pd.read_csv(
            DATA / "delhi_environmental_risk_2025.csv"
        )

        self.summary = pd.read_csv(
            DATA / "environmental_risk_summary.csv"
        )

        self.priority = pd.read_csv(
            DATA / "environmental_priority_grids.csv"
        )

        self.metadata = json.loads(
            (
                DATA / "environmental_risk_metadata.json"
            ).read_text(encoding="utf-8")
        )

        self.models = json.loads(
            (
                DATA / "ml_model_summary.json"
            ).read_text(encoding="utf-8")
        )

    def verify_sources(self):

        if self.manifest.get("hash_format") != "normalized-lf-v1":
            raise RuntimeError("Rebuild the knowledge base using the updated builder.")
        for filename, expected_hash in (
            self.manifest["source_hashes"].items()
        ):

            path = DATA / filename

            actual_hash = hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()

            if actual_hash != expected_hash:

                raise RuntimeError(
                    f"Source changed: {filename}. "
                    "Rebuild the knowledge base."
                )

    # ------------------------------------------
    # SEMANTIC RETRIEVAL
    # ------------------------------------------

    def text_search(self, question, top_k=5):
        vector = self.vectorizer.transform([question])
        scores = (self.text_matrix @ vector.T).toarray().ravel()
        return [dict(self.documents[int(i)], similarity=float(scores[i]))
                for i in np.argsort(scores)[::-1][:top_k] if scores[i] > 0]

    def semantic_search(self, question, top_k=5):
        if os.getenv("GEMINI_API_KEY") or os.getenv("GEOMIND_MODE") == "cloud" or os.name != "nt":
            return self.text_search(question, top_k)
        try:
            return self.local_semantic_search(question, top_k)
        except (requests.RequestException, ValueError, KeyError, IndexError):
            return self.text_search(question, top_k)

    def local_semantic_search(self, question, top_k=5):

        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={
                "model": self.embedding_model,
                "input": (
                    "search_query: " + question
                ),
                "keep_alive": "2m"
            },
            timeout=(3, 120)
        )

        response.raise_for_status()

        vector = np.asarray(
            response.json()["embeddings"][0],
            dtype=np.float32
        )

        norm = np.linalg.norm(vector)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid query embedding.")

        vector /= norm

        similarities = self.embeddings @ vector

        indices = np.argsort(
            similarities
        )[::-1][:top_k]

        results = []

        for index in indices:

            document = self.documents[
                int(index)
            ].copy()

            document["similarity"] = float(
                similarities[index]
            )

            results.append(document)

        return results

    # ------------------------------------------
    # STRUCTURED NUMERICAL RETRIEVAL
    # ------------------------------------------

    def structured_search(self, question):

        q = question.lower()
        intervention = bool(re.search(r"\b(recommend\w*|intervention\w*|mitigat\w*|suggest\w*|address\w*|tackle\w*|strateg\w*|solutions?|measures|actions?|prevent\w*|protect\w*|restore\w*|improv\w*|reduc\w*|manag\w*|prioriti[sz]\w*)\b", q)) or q.startswith(("how can ", "how should ", "what should ", "how to "))
        if intervention:
            q += " environmental risk priority vegetation loss thermal temperature dominant contribution hotspot"

        evidence = []

        def add(title, content, source):

            evidence.append({
                "id": f"S{len(evidence) + 1:03d}",
                "title": title,
                "content": str(content),
                "source": source
            })

        # Always provide project scope.

        add(
            "Assessment scope",
            json.dumps({
                "study_area": "Delhi, India",
                "observation_period": "May 2020-2025",
                "grid_resolution_m": 1000,
                "total_grid_cells": len(self.risk),
                "assessment_year": 2025
            }),
            "delhi_environmental_risk_2025.csv"
        )

        # Environmental risk.

        if any(word in q for word in [
            "risk", "stress", "priority",
            "intervention", "environmental",
            "critical", "category", "categories",
            "high", "worst", "stability"
        ]):

            add(
                "Environmental risk summary",
                self.summary.round(4).to_json(
                    orient="records"
                ),
                "environmental_risk_summary.csv"
            )

            add(
                "Environmental assessment metadata",
                json.dumps(self.metadata),
                "environmental_risk_metadata.json"
            )

        # Priority locations.

        if any(word in q for word in [
            "priority", "location", "where",
            "intervention", "worst",
            "critical", "top", "highest"
        ]):

            columns = [
                "Latitude",
                "Longitude",
                "Environmental_Stress_Index",
                "Environmental_Risk_Category",
                "Dominant_Stress_Indicator",
                "High_Priority_Stability_pct"
            ]

            add(
                "Ranked high-priority grids",
                self.priority.sort_values("Environmental_Stress_Index", ascending=False)[columns]
                .head(10)
                .round(4)
                .to_json(orient="records"),
                "environmental_priority_grids.csv"
            )

        # Annual satellite statistics.

        variables = []

        if any(word in q for word in [
            "ndvi", "vegetation", "greenery",
            "greenness", "forest"
        ]):
            variables.append("NDVI")

        if any(word in q for word in [
            "lst", "temperature", "heat",
            "thermal", "warming", "cooling"
        ]):
            variables.append("LST")

        if any(word in q for word in [
            "ndbi", "built-up", "built up",
            "urbanization", "construction"
        ]):
            variables.append("NDBI")

        years = [
            int(y)
            for y in re.findall(
                r"\b20\d{2}\b", q
            )
            if 2020 <= int(y) <= 2025
        ]

        # Provide the complete time series so
        # comparisons between years are possible.

        for variable in variables:

            records = []

            for year in range(2020, 2026):

                values = self.risk[
                    f"{variable}_{year}"
                ].dropna()

                records.append({
                    "Year": year,
                    "Mean": round(
                        float(values.mean()), 5
                    ),
                    "Min": round(
                        float(values.min()), 5
                    ),
                    "Max": round(
                        float(values.max()), 5
                    ),
                    "Valid_Cells": len(values)
                })

            add(
                f"{variable} annual grid statistics",
                json.dumps({
                    "requested_years": years,
                    "aggregation":
                        "Unweighted grid-cell mean",
                    "annual_statistics": records,
                    "unit": (
                        "degrees Celsius"
                        if variable == "LST"
                        else "dimensionless index"
                    ),
                    "mean_change_2020_2025": round(
                        records[-1]["Mean"]
                        - records[0]["Mean"],
                        5
                    )
                }),
                "delhi_environmental_risk_2025.csv"
            )

        # Vegetation-loss area.

        if any(word in q for word in [
            "vegetation", "loss", "ndvi",
            "deforestation", "green cover"
        ]):

            result = {}

            for period, loss_column, area_column in [
                (
                    "2020-2025",
                    "Loss_Area_km2",
                    "Valid_Area_km2"
                ),
                (
                    "2024-2025",
                    "Loss_Area_2024_2025_km2",
                    "Valid_Area_2024_2025_km2"
                )
            ]:

                subset = self.risk[
                    [loss_column, area_column]
                ].dropna()

                loss = float(
                    subset[loss_column].sum()
                )

                area = float(
                    subset[area_column].sum()
                )

                result[period] = {
                    "Detected_Loss_km2":
                        round(loss, 4),
                    "Valid_Observed_Area_km2":
                        round(area, 4),
                    "Loss_Percentage":
                        round(
                            loss / area * 100, 4
                        ) if area > 0 else None
                }

            add(
                "Detected vegetation-loss area",
                json.dumps(result),
                "delhi_environmental_risk_2025.csv"
            )

        # Hotspot statistics.

        if any(word in q for word in [
            "hotspot", "cluster", "dbscan"
        ]):

            hotspots = self.risk[
                self.risk["Historical_Hotspot"]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "1.0"])
            ]

            result = {
                "Clustered_Hotspot_Cells":
                    len(hotspots),
                "Clustered_Loss_Area_km2":
                    round(
                        float(
                            hotspots[
                                "Loss_Area_km2"
                            ].sum()
                        ),
                        4
                    )
            }

            if "Cluster_ID" in hotspots.columns:

                result["Clusters"] = int(
                    hotspots["Cluster_ID"].nunique()
                )

            add(
                "Historical hotspot statistics",
                json.dumps(result),
                "delhi_environmental_risk_2025.csv"
            )

        # Machine learning results.

        if any(word in q for word in [
            "model", "prediction", "machine learning",
            "accuracy", "precision", "recall",
            "classifier", "classification",
            "regression", "reliable", "reliability",
            "susceptibility", "forecast", "ml",
            "random forest", "ridge"
        ]):

            add(
                "Machine learning validation results",
                json.dumps(self.models),
                "ml_model_summary.json"
            )

        # Feature importance.

        if any(word in q for word in [
            "feature", "importance",
            "influence", "driver"
        ]):

            for filename in [
                "ml_feature_importance.csv",
                "ml_classification_feature_importance.csv"
            ]:

                table = pd.read_csv(
                    DATA / filename
                )

                add(
                    "Model permutation importance",
                    table.head(10)
                    .round(5)
                    .to_json(orient="records"),
                    filename
                )

        # Indicator contributions.

        if any(word in q for word in [
            "factor", "contribution",
            "dominant", "driver", "weight"
        ]):

            columns = [
                column
                for column in self.risk.columns
                if column.endswith("_Contribution")
            ]

            contributions = (
                self.risk[columns]
                .mean()
                .round(5)
                .to_dict()
            )

            add(
                "Mean indicator contributions",
                json.dumps(contributions),
                "delhi_environmental_risk_2025.csv"
            )

        # Coordinate-specific retrieval.

        coordinate_match = re.search(
            r"(-?\d{1,2}\.\d+)\s*,\s*"
            r"(-?\d{1,3}\.\d+)",
            question
        )

        if coordinate_match:

            latitude = float(
                coordinate_match.group(1)
            )

            longitude = float(
                coordinate_match.group(2)
            )

            if (
                -90 <= latitude <= 90
                and -180 <= longitude <= 180
            ):

                lat = np.radians(
                    self.risk["Latitude"].to_numpy()
                )

                lon = np.radians(
                    self.risk["Longitude"].to_numpy()
                )

                lat0 = np.radians(latitude)
                lon0 = np.radians(longitude)

                a = (
                    np.sin((lat - lat0) / 2) ** 2
                    + np.cos(lat0)
                    * np.cos(lat)
                    * np.sin((lon - lon0) / 2) ** 2
                )

                distance = (
                    6371.0088
                    * 2
                    * np.arcsin(
                        np.sqrt(np.clip(a, 0, 1))
                    )
                )

                index = int(
                    np.argmin(distance)
                )

                if distance[index] > 1.0:

                    add(
                        "Coordinate lookup",
                        (
                            "No assessed grid centroid "
                            "within 1 km of the supplied "
                            "coordinates."
                        ),
                        "delhi_environmental_risk_2025.csv"
                    )

                else:

                    columns = [
                        "Latitude",
                        "Longitude",
                        "Environmental_Stress_Index",
                        "Environmental_Risk_Category",
                        "Dominant_Stress_Indicator",
                        "NDVI_2025",
                        "LST_2025",
                        "NDBI_2025",
                        "Loss_Percentage_2024_2025",
                        "Risk_Category_Stability_pct"
                    ]

                    row = self.risk.iloc[index][
                        columns
                    ]

                    add(
                        "Nearest assessed grid centroid",
                        (
                            f"Distance: "
                            f"{distance[index]:.3f} km. "
                            "Nearest-centroid lookup, "
                            "not a boundary containment test. "
                            + row.to_json()
                        ),
                        "delhi_environmental_risk_2025.csv"
                    )

        return evidence

    # ------------------------------------------
    # COMBINED RETRIEVAL
    # ------------------------------------------

    def retrieve(self, question, top_k=5):

        structured = self.structured_search(
            question
        )

        semantic = self.semantic_search(
            question,
            top_k=top_k
        )

        # Explicitly retrieve intervention methodology instead of relying on lexical rank.
        intervention = bool(re.search(r"\b(recommend\w*|intervention\w*|mitigat\w*|suggest\w*|address\w*|tackle\w*|strateg\w*|solutions?|measures|actions?|prevent\w*|protect\w*|restore\w*|improv\w*|reduc\w*|manag\w*|prioriti[sz]\w*)\b", question.lower())) or question.lower().startswith(("how can ", "how should ", "what should ", "how to "))
        if intervention:
            titles = {"Environmental intervention guidance", "Environmental stress interpretation", "Weight sensitivity analysis", "Vegetation change detection", "Land surface temperature"}
            required = [doc for doc in self.documents if doc["title"] in titles]
            preferred = {"Ranked high-priority grids", "Environmental risk summary", "Detected vegetation-loss area", "Mean indicator contributions", "Assessment scope"}
            ordered = required + [item for item in structured if item["title"] in preferred] + [item for item in structured if item["title"] not in preferred] + semantic
            return list({item["id"]: item for item in ordered}.values())
        return structured + semantic
