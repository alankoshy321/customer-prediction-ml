from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def load_labeled_data(path: str | None = None) -> pd.DataFrame:
    """Load labeled historical data."""
    csv_path = config.RAW_DATA_PATH if path is None else path
    df = pd.read_csv(csv_path)
    if config.TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{config.TARGET_COL}' not found in data.")
    return df


def get_feature_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into X (features) and y (target)."""
    missing_features = [
        col
        for col in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
        if col not in df.columns
    ]
    if missing_features:
        raise ValueError(f"Missing expected feature columns: {missing_features}")

    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES].copy()
    y = df[config.TARGET_COL].astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, config.NUMERIC_FEATURES),
            ("cat", categorical_transformer, config.CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def load_scoring_data(path: str | None = None) -> pd.DataFrame:
    """Load unlabeled data to score (no target column required)."""
    csv_path = config.SCORING_INPUT_PATH if path is None else path
    df = pd.read_csv(csv_path)

    missing_features = [
        col
        for col in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
        if col not in df.columns
    ]
    if missing_features:
        raise ValueError(f"Missing expected feature columns in scoring data: {missing_features}")

    return df

