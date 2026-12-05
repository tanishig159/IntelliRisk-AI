"""
Model specifications and imbalance-handling strategies for Credit Card Fraud Detection.

Supports five algorithms under two imbalance-handling regimes:
1. Class-weighting (`class_weight='balanced'` / `scale_pos_weight`)
2. SMOTE oversampling applied strictly inside training folds via `imblearn.pipeline.Pipeline`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE


@dataclass(frozen=True)
class FraudModelSpec:
    """Definition of a fraud classifier with class-weighted and SMOTE variants."""

    name: str
    slug: str
    weighted_estimator: Any
    smote_estimator: Any
    param_grid: dict[str, list[Any]]


def _import_xgboost() -> Any:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "XGBoost is required for Fraud Detection modeling. "
            "Install it with: pip install xgboost>=2.0.0"
        ) from exc
    return XGBClassifier


def _import_lightgbm() -> Any:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for Fraud Detection modeling. "
            "Install it with: pip install lightgbm>=4.3.0"
        ) from exc
    return LGBMClassifier


def get_fraud_model_specs(
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> list[FraudModelSpec]:
    """
    Build the five candidate fraud detection model specifications.

    Parameter keys are prefixed with `classifier__` for compatibility with both
    `sklearn.pipeline.Pipeline` and `imblearn.pipeline.Pipeline`.
    """
    XGBClassifier = _import_xgboost()
    LGBMClassifier = _import_lightgbm()

    return [
        FraudModelSpec(
            name="Logistic Regression",
            slug="logistic_regression",
            weighted_estimator=LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=random_state,
            ),
            smote_estimator=LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                random_state=random_state,
            ),
            param_grid={
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
            },
        ),
        FraudModelSpec(
            name="Decision Tree",
            slug="decision_tree",
            weighted_estimator=DecisionTreeClassifier(
                class_weight="balanced",
                random_state=random_state,
            ),
            smote_estimator=DecisionTreeClassifier(
                random_state=random_state,
            ),
            param_grid={
                "classifier__max_depth": [6, 8],
                "classifier__min_samples_leaf": [15, 30],
            },
        ),
        FraudModelSpec(
            name="Random Forest",
            slug="random_forest",
            weighted_estimator=RandomForestClassifier(
                n_estimators=80,
                max_samples=0.35,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            smote_estimator=RandomForestClassifier(
                n_estimators=80,
                max_samples=0.35,
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            param_grid={
                "classifier__max_depth": [8, 10],
                "classifier__min_samples_leaf": [10],
            },
        ),
        FraudModelSpec(
            name="XGBoost",
            slug="xgboost",
            weighted_estimator=XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            smote_estimator=XGBClassifier(
                tree_method="hist",
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            param_grid={
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8],
                "classifier__colsample_bytree": [0.8],
            },
        ),
        FraudModelSpec(
            name="LightGBM",
            slug="lightgbm",
            weighted_estimator=LGBMClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=-1,
            ),
            smote_estimator=LGBMClassifier(
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=-1,
            ),
            param_grid={
                "classifier__n_estimators": [150, 250],
                "classifier__num_leaves": [31, 63],
                "classifier__learning_rate": [0.05, 0.1],
            },
        ),
    ]
