"""
FastAPI Backend — Trojan Detection IDS.

Loads the fitted Z-score scaler and all five trained ML models (Random Forest,
LightGBM, XGBoost, Logistic Regression, MLP) at startup and exposes:

  GET  /health          - service status
  POST /analyze         - Trojan probabilities for one network flow
  POST /analyze_batch   - Trojan probabilities for many flows in one request

Clients send RAW feature values; the server applies the same scaler that was
used for training before passing the data to the models.

Run:
    cd server && uvicorn main:app --host 0.0.0.0 --port 8000
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from NetworkPacket import NetworkPacket, NetworkPacketBatch  # noqa: E402

# ── Feature names (must match the training column order) ──────────
FEATURE_NAMES = [
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance",
    "Flow Bytes/s", "Flow Packets/s",
]

MODEL_DIR = Path(__file__).resolve().parent.parent / "preparing_data" / "ml_training" / "trained_models"
MODEL_FILES = {
    "random_forest": "random_forest.joblib",
    "lightgbm": "lightgbm.joblib",
    "xgboost": "xgboost.joblib",
    "logistic_regression": "logistic_regression.joblib",
    "mlp": "mlp.joblib",
}
SCALER_FILE = "scaler_z_score.joblib"

# Loaded artifacts (filled at startup; tests may set them directly)
state: dict = {"scaler": None, "models": {}}


def load_artifacts(model_dir: Path = MODEL_DIR) -> None:
    """Loads the scaler and all models into memory."""
    missing = [f for f in [SCALER_FILE, *MODEL_FILES.values()] if not (model_dir / f).exists()]
    if missing:
        raise RuntimeError(
            f"Missing files in {model_dir}: {', '.join(missing)}. "
            "Run the data-preparation and training scripts first (see README)."
        )
    print("[INFO] Loading scaler and ML models into server memory...")
    state["scaler"] = joblib.load(model_dir / SCALER_FILE)
    state["models"] = {name: joblib.load(model_dir / f) for name, f in MODEL_FILES.items()}
    print("[INFO] Scaler and all 5 models loaded successfully! Server is ready.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not state["models"]:
        load_artifacts()
    yield


app = FastAPI(title="Trojan Detection IDS", version="2.1", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    """
    Returns HTTP 422 without echoing the invalid input back.

    The default handler includes the rejected value in the response; for
    values such as Infinity this breaks JSON serialisation and turns the
    client error into an HTTP 500.
    """
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def predict(rows: list[list[float]]) -> list[dict]:
    """Scales the raw feature rows and returns per-model Trojan probabilities."""
    if state["scaler"] is None or not state["models"]:
        raise HTTPException(status_code=503, detail="Models are not loaded")

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    X = pd.DataFrame(state["scaler"].transform(df), columns=FEATURE_NAMES)

    # Probability of class 1 (Trojan) from every model, as native Python floats
    probs = {name: model.predict_proba(X)[:, 1] for name, model in state["models"].items()}
    return [
        {name: {"trojan_probability": round(float(p[i]), 4)} for name, p in probs.items()}
        for i in range(len(rows))
    ]


@app.get("/health")
def health():
    """Returns service status and the list of loaded models."""
    return {
        "status": "ok" if state["models"] else "not_ready",
        "models": list(state["models"].keys()),
        "n_features": len(FEATURE_NAMES),
    }


@app.post("/analyze")
def analyze_packet(packet: NetworkPacket):
    """
    Analyzes one network flow.

    Receives exactly 15 raw feature values (validated by Pydantic: wrong length,
    NaN or infinity -> HTTP 422) and returns the Trojan probability of every model.
    """
    return {"status": "success", "results": predict([packet.features])[0]}


@app.post("/analyze_batch")
def analyze_batch(batch: NetworkPacketBatch):
    """Analyzes up to 5000 network flows in one request (same output per flow as /analyze)."""
    return {"status": "success", "results": predict(batch.packets)}
