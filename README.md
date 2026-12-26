# GeoMind AI

### Geospatial Environmental Intelligence & AI-Assisted Decision Support

[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-Streamlit-red)](https://geomind-ai-delhi.streamlit.app/) [![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/) [![Repository](https://img.shields.io/badge/Source-GitHub-black)](https://github.com/ishanvi2809/GeoMind-AI)

GeoMind AI is an end-to-end geospatial AI platform for historical environmental assessment in Delhi, India. It integrates satellite imagery, spatial clustering, machine learning, environmental stress screening and retrieval-augmented generation (RAG) in an interactive, publicly deployed dashboard.

**[Launch the live application](https://geomind-ai-delhi.streamlit.app/)** · **[Explore the source code](https://github.com/ishanvi2809/GeoMind-AI)**

## Project highlights

| Spatial analytics | Machine learning | AI and deployment |
|---|---|---|
| 1,622 assessed grids | 0.835 held-out ROC-AUC | Gemini 3.5 Flash-Lite + RAG |
| 91.71 km² detected NDVI loss (2020–2025) | 65% lower regression RMSE vs zero-change baseline | Public Streamlit dashboard |
| 12 DBSCAN clusters | Spatially grouped validation | Local Ollama alternative |
| 5 high-priority screening grids | 24 historical predictors | Source-linked numerical and analytical answers |

These results describe historical May observations and spatial validation, not confirmed deforestation, future forecasting or independently validated environmental hazards.

## 1. Project Objectives

- Analyse historical vegetation conditions.
- Detect spatial vegetation loss and gain.
- Identify concentrated vegetation-loss hotspots.
- Assess land surface temperature variations.
- Analyse built-up land indicators.
- Develop spatially validated machine learning models.
- Generate environmental stress and priority maps.
- Provide evidence-grounded environmental intelligence.
- Integrate analytical outputs into an interactive dashboard.

## 2. Study Area and Scope

- Study area: Delhi, India
- Observation period: 2020–2025
- Observation month: May
- Spatial grid resolution: Approximately 1 km
- Assessed environmental grids: 1,622
- Assessment year: 2025

The system performs historical environmental assessment.
It is not a real-time monitoring or validated future
forecasting platform.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.13.3 |
| Satellite processing | Google Earth Engine |
| Vegetation imagery | Sentinel-2 SR Harmonized |
| Thermal imagery | Landsat 8/9 Collection 2 Level 2 |
| Data processing | Pandas, NumPy |
| Spatial analytics | DBSCAN, GeoPandas |
| Machine learning | Scikit-learn |
| Visualization | Plotly, Matplotlib, Folium |
| Street maps | OpenStreetMap |
| Dashboard | Streamlit |
| Local language model | Qwen 2.5 3B |
| Embedding model | Nomic Embed Text |
| Local AI runtime | Ollama |
| Hosted language model | Gemini 3.5 Flash-Lite (REST API) |
| Retrieval | Structured calculations, TF-IDF text retrieval, local Nomic embeddings and cosine similarity |
| Deployment | GitHub, Streamlit Community Cloud |

## 4. System Architecture

```mermaid
flowchart TD
    A[Sentinel-2 and Landsat Imagery] --> B[Google Earth Engine]
    B --> C[Cloud Masking and Annual Composites]
    C --> D[NDVI Analysis]
    C --> E[NDBI Analysis]
    C --> F[LST Analysis]
    D --> G[Vegetation Change Detection]
    G --> H[DBSCAN Hotspot Analysis]
    D --> I[Unified Spatial Dataset]
    E --> I
    F --> I
    H --> I
    I --> J[Feature Engineering]
    J --> K[Regression and Classification]
    I --> L[Environmental Stress Index]
    K --> M[Integrated Environmental Dataset]
    L --> M
    M --> N[Knowledge Base]
    N --> O[Structured and Document Retrieval]
    O --> P[Hybrid AI Assistant]
    P --> R[Gemini Cloud or Local Ollama]
    R --> Q
    M --> Q[Streamlit Dashboard]
    P --> Q
```

## 5. Analytical Methodology

### Vegetation Analysis

NDVI = (NIR - Red) / (NIR + Red)

Sentinel-2 surface reflectance imagery is filtered
for scene cloud cover below 30 percent and masked
using the scene classification layer.

Annual composites use median per-image NDVI values.

### Vegetation Change Detection

Historical change is calculated using May 2025
and May 2020 NDVI composites.

- Loss: NDVI change less than or equal to -0.10
- Gain: NDVI change greater than or equal to +0.10
- Stable: Change between these thresholds

Detected NDVI loss does not establish deforestation.

### Spatial Hotspot Analysis

DBSCAN identifies spatial clusters of grid cells
with concentrated vegetation loss.

Final parameters:

- Minimum candidate loss area: 0.15 km2
- Distance threshold: 1,600 metres
- Minimum samples: 3

The parameters were evaluated through sensitivity analysis.

### Built-up Index Analysis

NDBI = (SWIR - NIR) / (SWIR + NIR)

NDBI is used as a spectral built-up land proxy.
It does not independently confirm urban development.

### Land Surface Temperature

Landsat 8 and Landsat 9 surface temperature products
are processed using quality masking and annual
May median composites.

Temperature conversion:

LST Celsius = ST_B10 * 0.00341802 + 149 - 273.15

Surface temperature is distinct from air temperature.

### Feature Engineering

The unified dataset integrates annual NDVI,
NDBI, LST, vegetation change, hotspot information
and historical statistical features.

Machine learning predictors use observations
from 2020–2024.

The 2024–2025 outcomes are used as targets.

A total of 24 historical predictors are used.

### Machine Learning

Regression models:

- Ridge Regression
- Random Forest
- Gradient Boosting

Classification models:

- Logistic Regression
- Random Forest
- Gradient Boosting

Spatially grouped cross-validation and held-out
spatial blocks are used to reduce spatial leakage.

Models are selected using training cross-validation
rather than held-out test performance.

The classification target identifies grids where
at least 5 percent of valid observed area experienced
pixel-level NDVI loss of at least 0.10 during 2024–2025.

Classification eligibility requires at least
80 percent valid observation coverage.

### Environmental Stress Index

The Environmental Stress Index is a relative
composite screening score ranging from 0 to 100.

| Indicator | Weight |
|---|---:|
| Historical vegetation loss | 25% |
| Recent vegetation loss | 15% |
| Current thermal stress | 25% |
| Positive temperature change | 20% |
| Positive built-up index change | 15% |

Indicators are normalized before weighted aggregation.

Risk categories:

| Category | Score |
|---|---|
| Very Low | 0 to below 20 |
| Low | 20 to below 40 |
| Moderate | 40 to below 60 |
| High | 60 to below 80 |
| Very High | 80 to 100 |

Sensitivity analysis evaluates 1,000 alternative
weight scenarios with weight perturbations of
up to 30 percent followed by renormalization.

### AI Assistant: hybrid RAG architecture

The assistant routes questions by intent rather than sending every query to a language model.

- **Direct statistics:** deterministic calculations from processed datasets.
- **Methodology:** source-linked excerpts from the project knowledge base.
- **Analytical and multi-topic questions:** retrieved evidence supplied to Gemini 3.5 Flash-Lite when an API key is configured, or local Qwen 2.5 3B in the supported Windows environment.
- **Retrieval:** TF-IDF document search in hosted mode; Nomic embeddings and NumPy cosine similarity in local mode, with text retrieval fallback.
- **Safeguards:** citation identifier checks, historical forecasting restrictions and retrieved-evidence fallback when synthesis fails.

The knowledge base contains project methodology, statistics and analytical outputs. A normalized line-ending source manifest checks whether underlying analytical files have changed. Citation identifiers improve traceability but do not independently verify every generated claim.

## 6. Key Results

| Indicator | Result |
|---|---:|
| Assessed environmental grids | 1,622 |
| Historical NDVI loss | 91.7055 km2 |
| Historical loss share of valid area | 6.1675% |
| Recent NDVI loss, 2024–2025 | 40.9827 km2 |
| DBSCAN hotspot clusters | 12 |
| Clustered hotspot cells | 78 |
| Clustered vegetation loss | 15.9826 km2 |
| Grid mean LST change | -5.1762 Celsius |
| Mean Environmental Stress Index | 22.3913 |
| High-priority grids | 5 |
| Weight-robust priority grids | 4 |
| Mean risk category stability | 94.04% |

Historical and recent vegetation loss periods
overlap and must not be added together.

Grid mean LST statistics are unweighted spatial
grid averages. They may differ from the original
raster-based annual LST statistics.

The temperature endpoint difference does not
establish a long-term climate trend.

## 7. Machine Learning Results

### Selected Regression Model

Ridge Regression

| Metric | Held-out result |
|---|---:|
| MAE | 0.0233 |
| RMSE | 0.0311 |
| R-squared | 0.6677 |

Persistence baseline RMSE: 0.0891

The selected regression model reduces RMSE
by approximately 65 percent relative to the
zero-change baseline.

### Selected Classification Model

Random Forest

| Metric | Held-out result |
|---|---:|
| Average Precision | 0.6841 |
| ROC-AUC | 0.8348 |
| Precision | 0.5122 |
| Recall | 0.6667 |
| F1 Score | 0.5793 |
| Balanced Accuracy | 0.7684 |

The models assess historical outcomes in
spatially held-out locations.

They have not been validated for future years.

## 8. Environmental Risk Distribution

| Category | Grid cells |
|---|---:|
| Very Low | 772 |
| Low | 684 |
| Moderate | 161 |
| High | 5 |
| Very High | 0 |
| Total | 1,622 |

Four of the five high-priority grids retain
high-priority status in at least 80 percent
of the alternative weight scenarios.

## 9. Dashboard Features

The interactive dashboard includes:

1. Environmental overview
2. Vegetation intelligence
3. Spatial hotspots
4. Thermal intelligence
5. Machine learning intelligence
6. Environmental risk mapping
7. AI Assistant
8. Methodology and limitations
9. Data and report downloads

Users can explore annual observations,
interactive street maps, spatial filters,
model performance and environmental priorities.

## 10. Project Structure

```text
GeoMind-AI/
├── dashboard/
│   └── app.py
├── data/
│   ├── documents/
│   ├── knowledge_base/
│   ├── processed/
│   └── raw/
├── models/
│   ├── ndvi_prediction_model.joblib
│   └── vegetation_loss_classifier.joblib
├── notebooks/
├── reports/
├── src/
│   ├── analytics/
│   │   └── risk_mapping.py
│   ├── gee/
│   │   ├── test_gee.py
│   │   ├── ndvi_analysis.py
│   │   ├── vegetation_change.py
│   │   ├── change_detection.py
│   │   ├── hotspot_analysis.py
│   │   └── lst_analysis.py
│   ├── preprocessing/
│   │   └── feature_engineering.py
│   ├── models/
│   │   └── train_models.py
│   ├── rag/
│   │   ├── knowledge_base.py
│   │   └── retriever.py
│   └── llm/
│       └── assistant.py
├── .gitignore
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## 11. Installation

Install Python 3.13. Ollama is optional for dashboard exploration and hosted Gemini inference; install it for local LLM inference or knowledge base rebuilding.

Clone the repository:

```powershell
git clone https://github.com/ishanvi2809/GeoMind-AI.git
cd GeoMind-AI
```

Open PowerShell in the project root directory.

Create a virtual environment:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements-lock.txt file records the
complete original working Python environment.

For local AI inference or knowledge base rebuilding, download the local models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Verify Ollama:

```powershell
ollama list
```

## 12. Google Earth Engine Configuration

Google Earth Engine authentication and an
authorized Google Cloud project are required
to regenerate satellite-derived datasets.

Authenticate using:

```powershell
earthengine authenticate
```

The original implementation uses a configured
Google Cloud project ID.

For another account, update the Earth Engine
project configuration in the relevant scripts
to an authorized project.

Earth Engine authentication is not required
to explore existing processed outputs.

## 13. Running the Dashboard

The committed processed datasets allow dashboard exploration without Earth Engine authentication or an LLM. For local AI synthesis on Windows, start Ollama. Alternatively, configure Gemini as described below.

From the project root:

```powershell
python -m streamlit run dashboard/app.py
```

Open:

http://localhost:8501

Existing processed datasets, model outputs
and knowledge base files must be available.

Street map tiles require internet access.

## 14. Running the AI Assistant

### Hosted Gemini mode (optional)

Obtain an API key from [Google AI Studio](https://aistudio.google.com/). Set it in the current PowerShell session without committing it to Git:

```powershell
$secure = Read-Host "Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
Remove-Variable secure
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
python -m streamlit run dashboard/app.py
```

For Streamlit Community Cloud, configure the following in the application's private Secrets settings (not in the repository):

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEOMIND_MODE = "cloud"
```

Never commit credentials. Hosted generation depends on model availability and API quotas; public visitors share the configured application's quota. If generation is unavailable, the assistant can return retrieved evidence instead.

### Command-line assistant

```powershell
python src/llm/assistant.py
```

Example questions:

- How much vegetation was lost from 2020 to 2025?
- What are the high-priority environmental locations?
- How reliable is the classification model?
- How has land surface temperature changed?
- Explain the Environmental Stress Index.
- What interventions would you recommend for Delhi?
- How can vegetation loss and thermal stress be addressed together?
- Assess the grid at 28.5404, 76.8756.

Ask standalone questions for best results.

## 15. Rebuilding the Analytical Pipeline

Execute the following scripts in sequence
when regenerating the analytical outputs.

```powershell
python src/gee/test_gee.py
python src/gee/ndvi_analysis.py
python src/gee/vegetation_change.py
python src/gee/change_detection.py
python src/gee/hotspot_analysis.py
python src/gee/lst_analysis.py
python src/preprocessing/feature_engineering.py
python src/models/train_models.py
python src/analytics/risk_mapping.py
python src/rag/knowledge_base.py
```

Rebuilding requires Earth Engine access,
internet connectivity and sufficient processing time. Knowledge base rebuilding also requires the local Nomic embedding model and Ollama.

Rebuild the knowledge base whenever its
underlying analytical source files change.

## 16. Validation

Completed checks:

- Python source compilation
- Installed dependency compatibility
- Local AI model availability
- Grid identifier uniqueness
- Environmental stress score completeness
- Environmental stress score range
- Vegetation loss statistic consistency
- Risk category distribution consistency
- Saved machine learning model file availability
- Manual dashboard navigation
- Dashboard filtering and data downloads
- Structured AI retrieval
- Methodology retrieval
- Coordinate-based grid assessment
- Gemini API generation and local hybrid routing tests
- Public Streamlit deployment and manual public assistant tests (recommendations, multi-topic analysis and deterministic vegetation-loss retrieval)

Clean-environment installation and complete
pipeline regeneration require separate verification.

## 17. Limitations

- Analysis is restricted to Delhi and May 2020–2025.
- Satellite indices are indirect environmental indicators.
- NDVI loss does not establish confirmed deforestation.
- NDBI does not establish confirmed construction.
- LST is surface temperature, not air temperature.
- Grid centroids do not represent exact site boundaries.
- Environmental stress weights are analyst-defined.
- The index does not include population exposure.
- No independent field validation has been performed.
- Historical ML scores are not calibrated probabilities.
- Future-year forecasting has not been validated.
- Correlation does not establish causation.
- Sensitivity stability is not statistical confidence.
- Complex AI questions may return retrieved evidence rather than a synthesized answer.
- Generated answers may contain imprecise wording, unsupported interpretations or formatting errors despite citations; consult the underlying evidence.
- Hosted AI availability depends on API quotas and provider model availability.
- Risk indicator weights and normalization are study-specific; overlapping vegetation indicators may influence the composite score.

## 18. Intended Use

GeoMind AI is designed for environmental research,
historical spatial assessment, preliminary planning
and evidence-informed environmental screening.

It is a decision-support prototype and should not
replace field investigation, regulatory assessment
or professional environmental evaluation.

## 19. Project Status

**Functional research prototype — publicly deployed.** The dashboard, historical analytics, spatially validated ML models and hosted RAG assistant have been implemented and manually tested. Full clean-environment pipeline regeneration and independent field validation remain outside the verified release scope.

**Author:** Ishanvi Verma
