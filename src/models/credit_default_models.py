"""
Model specifications and hyperparameter search spaces for Credit Default prediction.

Supports five algorithms:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE


@dataclass(frozen=True)
class ModelSpec:
    """Definition of a candidate classifier and its CV hyperparameter grid."""

    name: str
    slug: str
    estimator: Any
    param_grid: dict[str, list[Any]]


def _import_xgboost() -> Any:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "XGBoost is required for Credit Default modeling. "
            "Install it with: pip install xgboost>=2.0.0"
        ) from exc
    return XGBClassifier


def _import_lightgbm() -> Any:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for Credit Default modeling. "
            "Install it with: pip install lightgbm>=4.3.0"
        ) from exc
    return LGBMClassifier


def get_credit_default_model_specs(
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> list[ModelSpec]:
    """
    Build the five candidate model specifications for Credit Default prediction.

    Parameter names are prefixed with `classifier__` for direct use inside
    a scikit-learn `Pipeline([("preprocessor", ...), ("classifier", ...)])`.
    """
    XGBClassifier = _import_xgboost()
    LGBMClassifier = _import_lightgbm()

    return [
        ModelSpec(
            name="Logistic Regression",
            slug="logistic_regression",
            estimator=LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                random_state=random_state,
            ),
            param_grid={
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        ModelSpec(
            name="Decision Tree",
            slug="decision_tree",
            estimator=DecisionTreeClassifier(random_state=random_state),
            param_grid={
                "classifier__max_depth": [4, 6, 8, 10],
                "classifier__min_samples_leaf": [20, 50, 100],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        ModelSpec(
            name="Random Forest",
            slug="random_forest",
            estimator=RandomForestClassifier(
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            param_grid={
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [8, 12, 16],
                "classifier__min_samples_leaf": [10, 25],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
        ),
        ModelSpec(
            name="XGBoost",
            slug="xgboost",
            estimator=XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=n_jobs,
            ),
            param_grid={
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8],
                "classifier__colsample_bytree": [0.8],
            },
        ),
        ModelSpec(
            name="LightGBM",
            slug="lightgbm",
            estimator=LGBMClassifier(
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=-1,
            ),
            param_grid={
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [-1, 6],
                "classifier__num_leaves": [31, 63],
                "classifier__learning_rate": [0.05, 0.1],
            },
        ),
    ]
