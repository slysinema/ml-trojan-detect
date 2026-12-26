# Trojan Detection IDS

Client-server system for detecting Trojan activity in network traffic using
machine learning. Five classifiers (Random Forest, LightGBM, XGBoost,
Logistic Regression, MLP) estimate the probability that a network flow is
malicious, based on 15 statistical flow features from the CIC-IDS2017 dataset.

- **Server** — FastAPI REST API (`server/`) that loads the scaler and the
  trained models and returns Trojan probabilities.
- **Client** — Streamlit web UI (`streamlit_app.py`) for uploading a CSV,
  setting the classification threshold and inspecting the results.
- **ML pipeline** — data preparation, training and evaluation scripts
  (`preparing_data/`).

## Project structure

```
ml-trojan-detect/
├── server/
│   ├── main.py                 # FastAPI app: /health, /analyze, /analyze_batch
│   └── NetworkPacket.py        # Pydantic request models (input validation)
├── streamlit_app.py            # Streamlit client
├── preparing_data/
│   ├── paths.py                # all paths + list of the 15 features
│   ├── datasets/               # raw / processed parquet files (Git LFS)
│   ├── preparing_datasets/     # loading, cleaning, split, scaling, SMOTE
│   ├── scripts/
│   │   ├── preparing_dataset.py    # full data-preparation pipeline
│   │   └── make_test_samples.py    # builds test_samples.csv for the demo
│   ├── ml_training/
│   │   ├── test_train_z_score.py   # trains the 5 models used by the server
│   │   ├── test_train_min_max.py   # comparison experiment (Min-Max)
│   │   ├── evaluate_models.py      # metrics table, ROC and PR curves
│   │   └── trained_models/         # scaler + models (.joblib)
│   └── graphics/               # confusion matrices, curves
├── tests/                      # pytest tests
└── requirements.txt
```

## Requirements

- Python 3.10+
- 16 GB RAM recommended for training (dataset after SMOTE > 1.3 M rows)
- Git LFS for the dataset files: `git lfs install && git lfs pull`

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Prepare data and train models

All commands are run from the project root.

```bash
# load + clean data, 80/20 split, Z-score / Min-Max scaling, SMOTE, save scalers
python -m preparing_data.scripts.preparing_dataset

# train the 5 models (saved to preparing_data/ml_training/trained_models/)
python -m preparing_data.ml_training.test_train_z_score

# metrics (CSV) + ROC and Precision-Recall curves (preparing_data/graphics/evaluation/)
python -m preparing_data.ml_training.evaluate_models

# demo CSV with raw feature values and true labels
python -m preparing_data.scripts.make_test_samples --benign 40 --trojan 10
```

## 2. Run the system

Terminal 1 — server:

```bash
cd server
uvicorn main:app --host 0.0.0.0 --port 8000
```

API documentation (Swagger UI): http://localhost:8000/docs

Terminal 2 — client (from the project root):

```bash
streamlit run streamlit_app.py
```

The UI opens at http://localhost:8501. Upload `test_samples.csv`, keep the
threshold at 0.90 and press **Analyze Traffic**.

## API

| Method | Endpoint         | Description                                   |
|--------|------------------|-----------------------------------------------|
| GET    | `/health`        | Service status and list of loaded models      |
| POST   | `/analyze`       | Probabilities for one flow                    |
| POST   | `/analyze_batch` | Probabilities for up to 5000 flows            |

`POST /analyze` request — exactly 15 **raw** feature values in this order:
Flow IAT Mean, Flow IAT Std, Flow IAT Max, Flow IAT Min, Total Fwd Packets,
Total Backward Packets, Fwd Packets Length Total, Bwd Packets Length Total,
Packet Length Min, Packet Length Max, Packet Length Mean, Packet Length Std,
Packet Length Variance, Flow Bytes/s, Flow Packets/s.

```json
{"features": [f1, f2, ..., f15]}
```

Response:

```json
{
  "status": "success",
  "results": {
    "random_forest":       {"trojan_probability": 0.9821},
    "lightgbm":            {"trojan_probability": 0.9934},
    "xgboost":             {"trojan_probability": 0.9756},
    "logistic_regression": {"trojan_probability": 0.4201},
    "mlp":                 {"trojan_probability": 0.9612}
  }
}
```

The server applies the saved Z-score scaler itself. Invalid input (wrong
number of values, non-numeric values, NaN / Infinity) returns HTTP 422.
The verdict is made on the client with the selected decision rule:

| Rule | Verdict | Test set, threshold 0.9 |
|------|---------|-------------------------|
| LightGBM (default) | Trojan if the LightGBM probability >= threshold | Recall 0.847, Precision 0.558, FPR 0.12 % |
| Any model | Trojan if at least one model's probability >= threshold | Recall 0.857, Precision 0.359, FPR 0.27 % |

## Tests

```bash
python -m pytest -v
```

Tests use small models trained on synthetic data and do not require the datasets.
