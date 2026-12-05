"""
Preprocessing preparation pipeline for the UCI Default of Credit Card Clients dataset.

Phase 1 scope:
- Feature and target separation (dropping non-predictive ID column).
- Leakage-safe, row-wise feature engineering and undocumented category cleanup.
- Categorical encoding (OneHotEncoder) and numerical scaling (StandardScaler).
- Stratified train-test splitting with reproducible random_state.
- Fitting transformers strictly on training data only.

No model training is performed in this module.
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CREDIT_DEFAULT_ID_COL,
    CREDIT_DEFAULT_TARGET,
    DEFAULT_TEST_SIZE,
    RANDOM_STATE,
)

PAY_STATUS_COLS: tuple[str, ...] = (
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
)
BILL_AMT_COLS: tuple[str, ...] = tuple(f"BILL_AMT{i}" for i in range(1, 7))
PAY_AMT_COLS: tuple[str, ...] = tuple(f"PAY_AMT{i}" for i in range(1, 7))
CATEGORICAL_COLS: tuple[str, ...] = ("SEX", "EDUCATION", "MARRIAGE")


@dataclass(frozen=True)
class CreditDefaultPreprocessorConfig:
    """Configuration for Credit Default preprocessing preparation."""

    target_column: str = CREDIT_DEFAULT_TARGET
    id_column: str = CREDIT_DEFAULT_ID_COL
    test_size: float = DEFAULT_TEST_SIZE
    random_state: int = RANDOM_STATE
    group_undocumented_categories: bool = True
    add_engineered_features: bool = True
    scale_numeric: bool = True


@dataclass
class PreparedCreditData:
    """Container holding split raw features, processed matrices, and fitted pipeline."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_processed: np.ndarray
    X_test_processed: np.ndarray
    preprocessor: Pipeline
    feature_names: list[str]
    config: CreditDefaultPreprocessorConfig


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless, row-wise feature cleaning and engineering for credit default data.

    All operations depend strictly on a single customer's row values, preventing
    any cross-sample data leakage.
    """

    def __init__(
        self,
        group_undocumented_categories: bool = True,
        add_engineered_features: bool = True,
    ) -> None:
        self.group_undocumented_categories = group_undocumented_categories
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> CreditFeatureEngineer:
        """Stateless fit method required by scikit-learn Pipeline."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic category normalization and financial feature engineering."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer expects a pandas DataFrame.")

        df = X.copy()

        if self.group_undocumented_categories:
            if "EDUCATION" in df.columns:
                # Codes 0, 5, 6 are undocumented in UCI metadata -> map to 4 ("Others")
                df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
            if "MARRIAGE" in df.columns:
                # Code 0 is undocumented in UCI metadata -> map to 3 ("Others")
                df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

        if self.add_engineered_features:
            bill_cols = [c for c in BILL_AMT_COLS if c in df.columns]
            pay_amt_cols = [c for c in PAY_AMT_COLS if c in df.columns]
            pay_stat_cols = [c for c in PAY_STATUS_COLS if c in df.columns]

            if bill_cols:
                df["TOTAL_BILL_AMT"] = df[bill_cols].sum(axis=1)
                df["AVG_BILL_AMT"] = df[bill_cols].mean(axis=1)
            if pay_amt_cols:
                df["TOTAL_PAY_AMT"] = df[pay_amt_cols].sum(axis=1)
                df["AVG_PAY_AMT"] = df[pay_amt_cols].mean(axis=1)

            if "LIMIT_BAL" in df.columns and "BILL_AMT1" in df.columns:
                safe_limit = df["LIMIT_BAL"].replace(0, np.nan)
                df["UTILIZATION_M1"] = (df["BILL_AMT1"] / safe_limit).fillna(0.0)
            if "LIMIT_BAL" in df.columns and "AVG_BILL_AMT" in df.columns:
                safe_limit = df["LIMIT_BAL"].replace(0, np.nan)
                df["AVG_UTILIZATION"] = (df["AVG_BILL_AMT"] / safe_limit).fillna(0.0)

            if "TOTAL_PAY_AMT" in df.columns and "TOTAL_BILL_AMT" in df.columns:
                positive_bill = np.maximum(df["TOTAL_BILL_AMT"], 0.0)
                df["PAY_TO_BILL_RATIO"] = df["TOTAL_PAY_AMT"] / (positive_bill + 1.0)

            if pay_stat_cols:
                df["NUM_DELAYED_MONTHS"] = (df[pay_stat_cols] > 0).sum(axis=1)
                df["MAX_REPAYMENT_DELAY"] = np.maximum(
                    df[pay_stat_cols].max(axis=1), 0
                )

        return df


def split_credit_features_target(
    df: pd.DataFrame,
    target_column: str = CREDIT_DEFAULT_TARGET,
    id_column: str = CREDIT_DEFAULT_ID_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X and target vector y, dropping ID to prevent leakage.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' missing from DataFrame.")

    cols_to_drop = [target_column]
    if id_column and id_column in df.columns:
        cols_to_drop.append(id_column)

    X = df.drop(columns=cols_to_drop).copy()
    y = df[target_column].astype(int).copy()
    return X, y


def build_credit_preprocessor(
    feature_columns: list[str],
    config: CreditDefaultPreprocessorConfig | None = None,
) -> Pipeline:
    """
    Construct an unfitted scikit-learn preprocessing Pipeline for Credit Default.

    Parameters
    ----------
    feature_columns : list[str]
        Input feature column names (after dropping ID and target).
    config : CreditDefaultPreprocessorConfig | None
        Preprocessing options.
    """
    cfg = config or CreditDefaultPreprocessorConfig()

    engineer = CreditFeatureEngineer(
        group_undocumented_categories=cfg.group_undocumented_categories,
        add_engineered_features=cfg.add_engineered_features,
    )

    # Infer post-engineering column list using an empty schema DataFrame
    sample_cols = engineer.transform(pd.DataFrame(columns=feature_columns)).columns.tolist()
    cat_cols = [c for c in CATEGORICAL_COLS if c in sample_cols]
    num_cols = [c for c in sample_cols if c not in cat_cols]

    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if cfg.scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=num_steps), num_cols),
            ("categorical", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", engineer),
            ("column_transformer", col_transformer),
        ]
    )


def prepare_credit_default_data(
    df: pd.DataFrame,
    config: CreditDefaultPreprocessorConfig | None = None,
) -> PreparedCreditData:
    """
    Split Credit Default data and fit preprocessing strictly on the training fold.
    """
    cfg = config or CreditDefaultPreprocessorConfig()
    X, y = split_credit_features_target(
        df, target_column=cfg.target_column, id_column=cfg.id_column
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_state,
    )

    preprocessor = build_credit_preprocessor(
        feature_columns=X_train.columns.tolist(),
        config=cfg,
    )
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_test_processed = preprocessor.transform(X_test)

    col_tf = preprocessor.named_steps["column_transformer"]
    feature_names = col_tf.get_feature_names_out().tolist()

    return PreparedCreditData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_processed=X_train_processed,
        X_test_processed=X_test_processed,
        preprocessor=preprocessor,
        feature_names=feature_names,
        config=cfg,
    )
