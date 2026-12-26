from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd


def _fit_transform(scaler, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fits the scaler on the training set only and applies it to both sets."""
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    return X_train_scaled, X_test_scaled, scaler


def min_max_scaler(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """Apply Min-Max scaling. Returns the scaled sets and the fitted scaler."""
    return _fit_transform(MinMaxScaler(), X_train, X_test)


def standard_scaler(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Apply Z-score standardization. Returns the scaled sets and the fitted scaler."""
    return _fit_transform(StandardScaler(), X_train, X_test)
