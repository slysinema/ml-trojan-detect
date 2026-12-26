"""
Unit and integration tests for the FastAPI server.

Real trained models are replaced with small models fitted on synthetic data,
so the tests run without the datasets and in a few seconds.
"""

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import main

N = len(main.FEATURE_NAMES)


class RecordingModel:
    """Fake model that remembers its input and returns a fixed probability."""
    def __init__(self, p: float = 0.3):
        self.p, self.last_X = p, None

    def predict_proba(self, X):
        self.last_X = np.asarray(X)
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


@pytest.fixture()
def client():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(100, 20, size=(200, N)), columns=main.FEATURE_NAMES)
    y = (X.iloc[:, 0] > 100).astype(int)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(pd.DataFrame(scaler.transform(X), columns=main.FEATURE_NAMES), y)
    main.state["scaler"] = scaler
    main.state["models"] = {name: model for name in main.MODEL_FILES}
    yield TestClient(main.app)          # lifespan is not run -> real models are not loaded
    main.state["scaler"], main.state["models"] = None, {}


def valid_features(value: float = 100.0) -> list[float]:
    return [value] * N


# ── /health ───────────────────────────────────────────────────────
def test_health_reports_loaded_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert sorted(r.json()["models"]) == sorted(main.MODEL_FILES)


# ── /analyze: correct input ───────────────────────────────────────
def test_analyze_returns_probability_for_all_models(client):
    r = client.post("/analyze", json={"features": valid_features()})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert set(body["results"]) == set(main.MODEL_FILES)
    for res in body["results"].values():
        assert 0.0 <= res["trojan_probability"] <= 1.0


def test_server_applies_scaler_before_models(client):
    recorder = RecordingModel()
    main.state["models"] = {name: recorder for name in main.MODEL_FILES}
    raw = [float(i * 10) for i in range(N)]
    client.post("/analyze", json={"features": raw})
    expected = main.state["scaler"].transform(pd.DataFrame([raw], columns=main.FEATURE_NAMES))
    np.testing.assert_allclose(recorder.last_X, expected)


# ── /analyze: invalid input -> 422, server keeps working ──────────
@pytest.mark.parametrize("features", [
    [1.0] * (N - 1),          # too few features
    [1.0] * (N + 1),          # too many features
    [],                       # empty
    ["abc"] + [1.0] * (N - 1),  # not a number
])
def test_analyze_rejects_invalid_input(client, features):
    r = client.post("/analyze", json={"features": features})
    assert r.status_code == 422


def test_analyze_rejects_missing_field(client):
    assert client.post("/analyze", json={}).status_code == 422


def test_analyze_rejects_infinity(client):
    r = client.post("/analyze", content='{"features": [' + ",".join(["Infinity"] + ["1"] * (N - 1)) + "]}",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_server_still_works_after_invalid_request(client):
    client.post("/analyze", json={"features": [1.0]})
    assert client.post("/analyze", json={"features": valid_features()}).status_code == 200


# ── /analyze_batch ────────────────────────────────────────────────
def test_batch_returns_one_result_per_flow(client):
    packets = [valid_features(v) for v in (50.0, 100.0, 150.0)]
    r = client.post("/analyze_batch", json={"packets": packets})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 3


def test_batch_matches_single_requests(client):
    packets = [valid_features(v) for v in (60.0, 140.0)]
    batch = client.post("/analyze_batch", json={"packets": packets}).json()["results"]
    for features, batch_res in zip(packets, batch):
        single = client.post("/analyze", json={"features": features}).json()["results"]
        for name in main.MODEL_FILES:
            assert math.isclose(single[name]["trojan_probability"], batch_res[name]["trojan_probability"])


def test_batch_rejects_empty_list(client):
    assert client.post("/analyze_batch", json={"packets": []}).status_code == 422


def test_batch_rejects_row_with_wrong_length(client):
    r = client.post("/analyze_batch", json={"packets": [valid_features(), [1.0] * 3]})
    assert r.status_code == 422


# ── Models not loaded ─────────────────────────────────────────────
def test_returns_503_when_models_not_loaded(client):
    main.state["models"] = {}
    assert client.post("/analyze", json={"features": valid_features()}).status_code == 503
    assert client.get("/health").json()["status"] == "not_ready"
