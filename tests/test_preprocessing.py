"""Unit tests for data preparation and the training helper (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from preparing_data.paths import FEATURE_NAMES
from preparing_data.preparing_datasets.normalization_scalers import standard_scaler, min_max_scaler
from preparing_data.preparing_datasets.smote_data import apply_smote
from preparing_data.preparing_datasets.train_test_split import preparing_train_test_split
from preparing_data.ml_training.train_and_evaluate_model import train_and_evaluate_model


@pytest.fixture()
def dataset():
    rng = np.random.default_rng(1)
    n, n_attack = 2000, 40
    df = pd.DataFrame(rng.gamma(2.0, 50.0, size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    df["y"] = 0
    df.loc[: n_attack - 1, "y"] = 1
    df.loc[: n_attack - 1, FEATURE_NAMES[0]] += 500        # make attacks separable
    df["Label"] = np.where(df["y"] == 1, "Bot", "Benign")
    return df


def test_split_is_80_20_and_stratified(dataset):
    X_train, X_test, y_train, y_test = preparing_train_test_split(dataset)
    assert len(X_test) == pytest.approx(0.2 * len(dataset), abs=1)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.002)
    assert list(X_train.columns) == FEATURE_NAMES


def test_scaler_is_fitted_on_training_set_only(dataset):
    X_train, X_test, _, _ = preparing_train_test_split(dataset)
    X_train_z, X_test_z, scaler = standard_scaler(X_train, X_test)
    np.testing.assert_allclose(scaler.mean_, X_train.mean().values)
    np.testing.assert_allclose(X_train_z.mean().values, 0, atol=1e-9)
    assert not np.allclose(X_test_z.mean().values, 0, atol=1e-9)


def test_min_max_scaler_maps_training_data_to_unit_interval(dataset):
    X_train, X_test, _, _ = preparing_train_test_split(dataset)
    X_train_mm, _, _ = min_max_scaler(X_train, X_test)
    assert X_train_mm.min().min() == pytest.approx(0)
    assert X_train_mm.max().max() == pytest.approx(1)


def test_smote_balances_classes(dataset):
    X_train, _, y_train, _ = preparing_train_test_split(dataset)
    X_res, y_res = apply_smote(X_train, y_train)
    counts = pd.Series(y_res).value_counts()
    assert counts[0] == counts[1] == (y_train == 0).sum()
    assert len(X_res) == len(y_res)


class CountingModel:
    """Wraps a model and counts fit() calls."""
    def __init__(self, model):
        self.model, self.fit_calls = model, 0

    def fit(self, X, y):
        self.fit_calls += 1
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def test_model_is_trained_once_for_all_thresholds(dataset, tmp_path):
    from sklearn.linear_model import LogisticRegression
    X_train, X_test, y_train, y_test = preparing_train_test_split(dataset)
    model = CountingModel(LogisticRegression(max_iter=1000))
    summary = train_and_evaluate_model("Test", model, X_train, X_test,
                                       y_train.to_frame(), y_test.to_frame(),
                                       thresholds=(0.5, 0.9), save_dir=tmp_path)
    assert model.fit_calls == 1
    assert set(summary["thresholds"]) == {"0.5", "0.9"}
    for cm in summary["thresholds"].values():
        assert cm["tp"] + cm["fn"] == int(y_test.sum())
        assert cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"] == len(y_test)
