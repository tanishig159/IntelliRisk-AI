"""
Preprocessing preparation pipeline for the Kaggle Credit Card Fraud Detection dataset.

Phase 1 scope:
- Feature and target separation.
- Optional, explicit duplicate handling (never silent).
- Leakage-safe row-wise temporal/amount transforms and RobustScaler preprocessing.
- Stratified train-test splitting BEFORE any resampling.
- Class imbalance analysis and training-only SMOTE integration helper.

IMPORTANT:
- Never apply SMOTE before `train_test_split`.
- No model training is performed in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import DEFAULT_TEST_SIZE, FRAUD_TARGET, RANDOM_STATE

PCA_COLS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))


@dataclass(frozen=True)
class FraudPreprocessorConfig:
    """Configuration for Fraud Detection preprocessing preparation."""

    target_column: str = FRAUD_TARGET
    test_size: float = DEFAULT_TEST_SIZE
    random_state: int = RANDOM_STATE
    drop_duplicates: bool = False
    add_engineered_features: bool = True
    scale_pca_features: bool = False


@dataclass
class PreparedFraudData:
    """Container holding split fraud data, processed arrays, and imbalance stats."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_processed: np.ndarray
    X_test_processed: np.ndarray
    preprocessor: Pipeline
    feature_names: list[str]
    train_imbalance_report: dict[str, Any]
    test_imbalance_report: dict[str, Any]
    config: FraudPreprocessorConfig


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless, row-wise feature engineering for credit card fraud transactions.

    Adds:
    - `HOUR_OF_DAY`: `(Time / 3600.0) % 24.0` capturing diurnal transaction cycle.
    - `LOG_AMOUNT`: `np.log1p(Amount)` stabilizing right-skewed transaction amounts.
    """

    def __init__(self, add_engineered_features: bool = True) -> None:
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> FraudFeatureEngineer:
        """Stateless fit method required by scikit-learn Pipeline."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply row-wise deterministic transformations."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudFeatureEngineer expects a pandas DataFrame.")

        df = X.copy()
        if self.add_engineered_features:
            if "Time" in df.columns:
                df["HOUR_OF_DAY"] = (df["Time"] / 3600.0) % 24.0
            if "Amount" in df.columns:
                df["LOG_AMOUNT"] = np.log1p(np.maximum(df["Amount"], 0.0))
        return df


def analyze_class_imbalance(y: pd.Series | np.ndarray) -> dict[str, Any]:
    """
    Compute class counts, percentages, imbalance ratio, and recommended
    `scale_pos_weight` for imbalanced binary classification.
    """
    series = pd.Series(y)
    counts = series.value_counts().to_dict()
    total = int(len(series))
    neg_count = int(counts.get(0, 0))
    pos_count = int(counts.get(1, 0))

    imbalance_ratio = (neg_count / pos_count) if pos_count > 0 else float("inf")
    fraud_pct = (pos_count / total * 100.0) if total > 0 else 0.0

    return {
        "total_samples": total,
        "genuine_count": neg_count,
        "fraud_count": pos_count,
        "fraud_percentage": round(fraud_pct, 4),
        "imbalance_ratio": round(imbalance_ratio, 2)
        if np.isfinite(imbalance_ratio)
        else imbalance_ratio,
        "recommended_scale_pos_weight": round(imbalance_ratio, 4)
        if np.isfinite(imbalance_ratio)
        else None,
    }


def split_fraud_features_target(
    df: pd.DataFrame,
    target_column: str = FRAUD_TARGET,
    drop_duplicates: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate fraud features and target.

    Duplicates are retained by default (`drop_duplicates=False`) so records are
    never silently discarded without explicit configuration.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' missing from DataFrame.")

    working_df = df.drop_duplicates().copy() if drop_duplicates else df
    X = working_df.drop(columns=[target_column]).copy()
    y = working_df[target_column].astype(int).copy()
    return X, y


def build_fraud_preprocessor(
    feature_columns: list[str],
    config: FraudPreprocessorConfig | None = None,
) -> Pipeline:
    """
    Construct an unfitted scikit-learn preprocessing Pipeline for Fraud Detection.

    Uses RobustScaler on `Time`, `Amount`, and derived temporal/log-amount columns
    because `Amount` contains extreme outliers while `V1`..`V28` are already PCA-scaled.
    """
    cfg = config or FraudPreprocessorConfig()
    engineer = FraudFeatureEngineer(
        add_engineered_features=cfg.add_engineered_features
    )
    sample_cols = engineer.transform(
        pd.DataFrame(columns=feature_columns)
    ).columns.tolist()

    robust_cols = [
        c
        for c in ("Time", "Amount", "HOUR_OF_DAY", "LOG_AMOUNT")
        if c in sample_cols
    ]
    pca_cols = [c for c in PCA_COLS if c in sample_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if robust_cols:
        transformers.append(
            (
                "robust_scaled",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", RobustScaler()),
                    ]
                ),
                robust_cols,
            )
        )

    if pca_cols:
        pca_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if cfg.scale_pca_features:
            pca_steps.append(("scaler", RobustScaler()))
        transformers.append(("pca_features", Pipeline(steps=pca_steps), pca_cols))

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", engineer),
            ("column_transformer", col_transformer),
        ]
    )


def prepare_fraud_data(
    df: pd.DataFrame,
    config: FraudPreprocessorConfig | None = None,
) -> PreparedFraudData:
    """
    Perform stratified train-test split and fit preprocessing strictly on X_train.
    """
    cfg = config or FraudPreprocessorConfig()
    X, y = split_fraud_features_target(
        df,
        target_column=cfg.target_column,
        drop_duplicates=cfg.drop_duplicates,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_state,
    )

    preprocessor = build_fraud_preprocessor(
        feature_columns=X_train.columns.tolist(),
        config=cfg,
    )
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_test_processed = preprocessor.transform(X_test)

    col_tf = preprocessor.named_steps["column_transformer"]
    feature_names = col_tf.get_feature_names_out().tolist()

    return PreparedFraudData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_processed=X_train_processed,
        X_test_processed=X_test_processed,
        preprocessor=preprocessor,
        feature_names=feature_names,
        train_imbalance_report=analyze_class_imbalance(y_train),
        test_imbalance_report=analyze_class_imbalance(y_test),
        config=cfg,
    )


def apply_smote_to_training_data(
    X_train: np.ndarray | pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    sampling_strategy: float | str = "auto",
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray | pd.DataFrame, np.ndarray | pd.Series]:
    """
    Apply SMOTE oversampling strictly to the training split (Phase 2 helper).

    NEVER call this function before `train_test_split`; synthetic samples must
    never leak into validation or test folds.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:
        raise ImportError(
            "SMOTE requires 'imbalanced-learn'. "
            "Install it with: pip install imbalanced-learn"
        ) from exc

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=random_state,
    )
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled
